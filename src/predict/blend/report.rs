use super::{NeighborClassifier, ReferenceSupport, data, metrics};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::path::Path;

/// Scores on the same labeled query rows. Higher accuracy is better;
/// lower Brier score and log loss are better.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct NeighborMetrics {
    pub correct: u64,
    pub accuracy: f64,
    /// Mean squared error for class 1 in binary classification, or mean
    /// sum of squared errors across all classes in multiclass.
    pub brier_score: f64,
    /// Mean negative natural log probability of the true class. `None`
    /// means infinite loss: at least one correct class had zero support.
    pub log_loss: Option<f64>,
    /// Rows where the rule assigns exactly zero mass to the true label.
    pub zero_support: u64,
}

/// Paired comparison of the network alone and the selected neighbor rule.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NeighborComparison {
    pub rows: u64,
    pub input_sha256: String,
    pub network: NeighborMetrics,
    pub blended: NeighborMetrics,
    /// Query rows that actually searched the training index.
    pub searched: u64,
    /// Different top classes, including switches between two wrong answers.
    pub changed: u64,
    /// Network wrong, blend correct.
    pub helped: u64,
    /// Network correct, blend wrong.
    pub hurt: u64,
}

#[derive(Default)]
struct Totals {
    correct: u64,
    brier: f64,
    loss: f64,
    zero: u64,
}

impl Totals {
    fn add(&mut self, actual: usize, prediction: usize, p: &[f64], loss: Option<f64>) {
        self.correct += u64::from(actual == prediction);
        for (i, &prob) in p.iter().enumerate().skip(usize::from(p.len() == 2)) {
            self.brier += (prob - f64::from(i == actual)).powi(2);
        }
        if let Some(value) = loss {
            self.loss += value;
        } else {
            self.zero += 1;
        }
    }

    fn finish(self, rows: u64) -> NeighborMetrics {
        let n = rows as f64;
        NeighborMetrics {
            correct: self.correct,
            accuracy: self.correct as f64 / n,
            brier_score: self.brier / n,
            log_loss: (self.zero == 0).then_some(self.loss / n),
            zero_support: self.zero,
        }
    }
}

// Sum the two masses in log space. A finite network logit gap can be much
// larger than 745, where even float64 softmax probabilities round to zero.
pub(super) fn loss(network: f64, weight: f64, votes: u32, k: usize) -> Option<f64> {
    if weight == 0. {
        return Some(network);
    }
    if weight == 1. {
        return (votes > 0).then(|| -(f64::from(votes) / k as f64).ln());
    }
    let a = network - (-weight).ln_1p();
    if votes == 0 {
        return Some(a);
    }
    // Near probability one, sum the two error probabilities instead. This
    // preserves a confident network's contribution even for unanimous votes.
    if network < std::f64::consts::LN_2 {
        let miss =
            weight * ((k - votes as usize) as f64 / k as f64) - (1. - weight) * (-network).exp_m1();
        if miss < 0.5 {
            return Some(-(-miss).ln_1p());
        }
    }
    let b = -weight.ln() - (f64::from(votes) / k as f64).ln();
    Some((a.min(b) - (-(a - b).abs()).exp().ln_1p()).max(0.))
}

// For a represented truth, q = P(represented) × blend(P(truth | represented), votes).
// Work in log space even if the entire represented mass underflows in softmax.
pub(super) fn partial_loss(
    raw: &[f32],
    actual: usize,
    support: &ReferenceSupport,
    direct: f64,
    weight: f64,
    votes: u32,
    k: usize,
) -> Option<f64> {
    if !support.flags()[actual] || support.represented() == 1 {
        return Some(direct);
    }
    let mut peaks = [f64::NEG_INFINITY; 2];
    for (&z, &seen) in raw.iter().zip(support.flags()) {
        let i = usize::from(seen);
        peaks[i] = peaks[i].max(f64::from(z));
    }
    let mut tails = [0.; 2];
    let mut skipped = [false; 2];
    for (&z, &seen) in raw.iter().zip(support.flags()) {
        let i = usize::from(seen);
        let delta = f64::from(z) - peaks[i];
        if delta == 0. && !skipped[i] {
            skipped[i] = true;
        } else {
            tails[i] += delta.exp();
        }
    }
    let [outside, inside] = tails.map(f64::ln_1p);
    let log_odds = peaks[0] - peaks[1] + outside - inside;
    let mass_loss = log_odds.max(0.) + (-log_odds.abs()).exp().ln_1p();
    let conditional = peaks[1] - f64::from(raw[actual]) + inside;
    loss(conditional, weight, votes, k).map(|v| mass_loss + v)
}

impl NeighborClassifier<'_> {
    /// Compare both predictions on a labeled CSV in one pass. A byte-for-byte
    /// copy of a CSV reference is rejected. Check split independence yourself:
    /// file hashes cannot detect overlapping subsets or reordered rows.
    ///
    /// Loss uses the original logits, without clipping tiny probabilities.
    /// The model and the vote share one embedding per query.
    pub fn compare_csv(&self, input: &Path) -> Result<NeighborComparison> {
        let mut network = Totals::default();
        let mut blended = Totals::default();
        let (mut changed, mut helped, mut hurt) = (0, 0, 0);
        let mut searched = 0;
        let support = self.partial_support();
        let split = data::scan_batches(
            input,
            &self.model.profile,
            self.options.batch_size,
            |batch| {
                self.visit(&self.embed(batch)?, |i, logits, scores| {
                    let actual = batch.y[i] as usize;
                    let mut binary = [0.; 2];
                    let raw = metrics::class_logits(logits, &mut binary);
                    let best = scores.network_class;
                    let gap = f64::from(raw[best]) - f64::from(raw[actual]);
                    let direct = gap + scores.tail.ln_1p();
                    let mixed = if scores.neighbors == 0 {
                        Some(direct)
                    } else {
                        searched += 1;
                        let votes = scores.counts[actual];
                        if let Some(s) = support {
                            partial_loss(
                                raw,
                                actual,
                                s,
                                direct,
                                self.options.weight,
                                votes,
                                scores.neighbors,
                            )
                        } else {
                            loss(direct, self.options.weight, votes, scores.neighbors)
                        }
                    };
                    network.add(actual, best, &scores.network, Some(direct));
                    blended.add(actual, scores.prediction, &scores.blended, mixed);
                    if best != scores.prediction {
                        changed += 1;
                        helped += u64::from(scores.prediction == actual);
                        hurt += u64::from(best == actual);
                    }
                    Ok(())
                })
            },
        )?;
        ensure!(
            self.reference_sha256() != Some(split.sha256.as_str()),
            "evaluation requires a separate split from the neighbor reference"
        );
        Ok(NeighborComparison {
            rows: split.rows,
            input_sha256: split.sha256,
            network: network.finish(split.rows),
            blended: blended.finish(split.rows),
            searched,
            changed,
            helped,
            hurt,
        })
    }
}
