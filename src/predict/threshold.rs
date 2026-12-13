//! Cost-sensitive decisions for frozen binary classifiers. Search over raw
//! logits, since even distinct scores can round to the same probability.
use super::{Kernel, Predictor, Row, Task, data, metrics::Scores, storage};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

/// Positive integer costs in a common unit. Class 1 is positive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorCosts {
    pub false_positive: u32,
    pub false_negative: u32,
}

impl ErrorCosts {
    fn validate(self) -> Result<()> {
        ensure!(
            self.false_positive > 0 && self.false_negative > 0,
            "false positive and false negative costs must both be positive"
        );
        Ok(())
    }

    // Exact even for u64::MAX rows. See proofs/Threshold.lean.
    fn cost(self, fp: u64, missed: u64) -> u128 {
        u128::from(fp) * u128::from(self.false_positive)
            + u128::from(missed) * u128::from(self.false_negative)
    }
}

/// Counts, positive-class precision and recall, and the cost of all mistakes.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DecisionMetrics {
    pub true_negative: u64,
    pub false_positive: u64,
    pub false_negative: u64,
    pub true_positive: u64,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub total_cost: u128,
}

/// Compare the usual class decision with a fixed threshold on the same rows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DecisionReport {
    pub rows: u64,
    pub costs: ErrorCosts,
    /// Predict 1 only when the positive logit is strictly greater than zero.
    pub default: DecisionMetrics,
    pub selected: DecisionMetrics,
}

#[derive(Default)]
struct Counts {
    // Both histograms are indexed by actual class.
    labels: [u64; 2],
    default_positive: [u64; 2],
}

impl Counts {
    fn add(&mut self, logit: f32, label: usize) {
        self.labels[label] += 1;
        self.default_positive[label] += u64::from(logit > 0.);
    }

    fn report(&self, costs: ErrorCosts, selected: [u64; 2]) -> DecisionReport {
        let [neg, pos] = self.labels;
        let metrics = |[fp, tp]: [u64; 2]| DecisionMetrics {
            true_negative: neg - fp,
            false_positive: fp,
            false_negative: pos - tp,
            true_positive: tp,
            precision: (tp + fp > 0).then(|| tp as f64 / (tp + fp) as f64),
            recall: (pos > 0).then(|| tp as f64 / pos as f64),
            total_cost: costs.cost(fp, pos - tp),
        };
        DecisionReport {
            rows: neg + pos,
            costs,
            default: metrics(self.default_positive),
            selected: metrics(selected),
        }
    }

    fn select<const N: usize>(
        &self,
        costs: ErrorCosts,
        scores: Scores<N>,
    ) -> Result<(Option<f32>, DecisionReport)> {
        ensure!(
            !self.labels.contains(&0),
            "threshold selection needs both binary labels"
        );
        let positives = self.labels[1];
        // Start with no alerts. Move entire tie groups into the positive
        // class and only accept a strict improvement: fewer alerts win ties.
        let mut best = costs.cost(0, positives);
        let mut cutoff = None;
        let mut selected = [0; 2];
        let (mut fp, mut tp) = (0, 0);
        scores.groups(|logit, [neg, pos]| {
            fp += neg;
            tp += pos;
            let candidate = costs.cost(fp, positives - tp);
            if candidate < best {
                best = candidate;
                cutoff = Some(logit);
                selected = [fp, tp];
            }
        })?;
        Ok((cutoff, self.report(costs, selected)))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    version: u32,
    model_sha256: String,
    selection_sha256: String,
    rows: u64,
    costs: ErrorCosts,
    min_logit: Option<f32>,
}

impl Parameters {
    fn digest(&self) -> Result<String> {
        let mut hash = Sha256::new();
        hash.update(b"tabrivet-binary-threshold-v1\0");
        hash.update(serde_json::to_vec(self)?);
        Ok(hex::encode(hash.finalize()))
    }
}

/// A checksummed decision rule bound to one binary model. Create it with
/// [`Predictor::select_threshold`], then use [`Predictor::thresholded`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BinaryThreshold {
    parameters: Parameters,
    sha256: String,
}

impl BinaryThreshold {
    /// Inclusive lower bound for class 1. `None` means always choose class 0.
    pub fn min_logit(&self) -> Option<f32> {
        self.parameters.min_logit
    }

    pub fn costs(&self) -> ErrorCosts {
        self.parameters.costs
    }

    fn positive(&self, logit: f32) -> bool {
        self.min_logit().is_some_and(|min| logit >= min)
    }

    fn validate(&self) -> Result<()> {
        let p = &self.parameters;
        p.costs.validate()?;
        ensure!(
            p.version == 1
                && p.rows >= 2
                && p.min_logit.is_none_or(f32::is_finite)
                && [&p.model_sha256, &p.selection_sha256]
                    .iter()
                    .all(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())),
            "invalid threshold parameters"
        );
        ensure!(p.digest()? == self.sha256, "threshold checksum mismatch");
        Ok(())
    }

    /// Atomically create a new JSON file.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        storage::atomic(path, false, |file| {
            Ok(serde_json::to_writer_pretty(file, self)?)
        })
    }

    /// Load a saved decision rule and verify its checksum.
    pub fn load(path: &Path) -> Result<Self> {
        let rule: Self = storage::read_sidecar(path, "threshold")?;
        rule.validate()?;
        Ok(rule)
    }
}

impl Predictor {
    /// Minimize total error cost on a labeled selection CSV containing both
    /// classes. Reserve a separate test split. Equal costs favor fewer alerts.
    /// The exact sort spills to disk above 1,048,576 rows.
    pub fn select_threshold(
        &self,
        path: &Path,
        batch_size: usize,
        costs: ErrorCosts,
    ) -> Result<(BinaryThreshold, DecisionReport)> {
        ensure!(
            self.profile.schema.task == Task::Binary,
            "thresholds require a binary classifier"
        );
        costs.validate()?;
        let kernel = Kernel::new(self)?;
        let mut counts = Counts::default();
        let mut scores: Scores = Scores::default();
        let split = data::scan_batches(path, &self.profile, batch_size, |batch| {
            let raw = kernel.score(&batch.x, batch.y.len())?;
            for (z, &y) in raw.into_iter().zip(&batch.y) {
                counts.add(z, y as usize);
                scores.push(z, y as usize)?;
            }
            Ok(())
        })?;
        if let Some(inputs) = &self.checkpoint_inputs {
            ensure!(
                inputs.train.sha256 != split.sha256,
                "select the threshold outside the training split"
            );
        }
        let (min_logit, report) = counts.select(costs, scores)?;
        let parameters = Parameters {
            version: 1,
            model_sha256: self.content_sha256.clone(),
            selection_sha256: split.sha256,
            rows: split.rows,
            costs,
            min_logit,
        };
        let rule = BinaryThreshold {
            sha256: parameters.digest()?,
            parameters,
        };
        Ok((rule, report))
    }

    /// Verify the model identity once before serving a fixed threshold.
    pub fn thresholded<'a>(&'a self, rule: &'a BinaryThreshold) -> Result<Thresholded<'a>> {
        rule.validate()?;
        ensure!(
            self.profile.schema.task == Task::Binary
                && self.content_sha256 == rule.parameters.model_sha256,
            "threshold belongs to a different model"
        );
        Ok(Thresholded {
            model: self,
            rule,
            kernel: Kernel::new(self)?,
        })
    }
}

/// A decision may differ from the highest-probability class.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BinaryDecision {
    pub prediction: usize,
    /// Unmodified model probabilities for classes 0 and 1.
    pub probabilities: [f64; 2],
}

/// A binary predictor with a fixed cost-sensitive decision rule.
pub struct Thresholded<'a> {
    model: &'a Predictor,
    rule: &'a BinaryThreshold,
    kernel: Kernel<'a>,
}

impl Thresholded<'_> {
    fn decision(&self, z: f32) -> BinaryDecision {
        let other = (-f64::from(z).abs()).exp();
        let weights = if z > 0. { [other, 1.] } else { [1., other] };
        BinaryDecision {
            prediction: usize::from(self.rule.positive(z)),
            probabilities: weights.map(|w| w / (1. + other)),
        }
    }

    /// Decide on one row in fitted schema order.
    pub fn predict(&self, row: Row<'_>) -> Result<BinaryDecision> {
        let inputs = self.model.encode_batch(std::iter::once(row))?;
        Ok(self.decision(self.kernel.score(&inputs, 1)?[0]))
    }

    /// Decide on a nonempty batch of mixed rows in input order.
    pub fn predict_batch(&self, rows: &[Row<'_>]) -> Result<Vec<BinaryDecision>> {
        let inputs = self.model.encode_batch(rows.iter().copied())?;
        Ok(self
            .kernel
            .score(&inputs, rows.len())?
            .into_iter()
            .map(|z| self.decision(z))
            .collect())
    }

    /// Write decisions and the original probabilities to a new CSV.
    pub fn predict_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        storage::atomic(output, false, |file| {
            let mut writer = csv::Writer::from_writer(file);
            writer.write_record(["prediction", "probability_0", "probability_1"])?;
            let rows = data::batches(input, &self.model.profile, false, batch_size, |batch| {
                for z in self.kernel.score(&batch.x, batch.y.len())? {
                    let d = self.decision(z);
                    writer.serialize((d.prediction, d.probabilities))?;
                }
                Ok(())
            })?;
            writer.flush()?;
            Ok(rows)
        })
    }

    /// Compare both decisions on fresh labels. No sorting or refitting.
    pub fn evaluate(&self, path: &Path, batch_size: usize) -> Result<DecisionReport> {
        let mut counts = Counts::default();
        let mut selected = [0; 2];
        let split = data::scan_batches(path, &self.model.profile, batch_size, |batch| {
            let raw = self.kernel.score(&batch.x, batch.y.len())?;
            for (z, &y) in raw.into_iter().zip(&batch.y) {
                counts.add(z, y as usize);
                selected[y as usize] += u64::from(self.rule.positive(z));
            }
            Ok(())
        })?;
        ensure!(
            split.sha256 != self.rule.parameters.selection_sha256,
            "evaluate on different rows from threshold selection"
        );
        Ok(counts.report(self.rule.costs(), selected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spilled_threshold_matches_exhaustive_decisions_including_saturated_ties() -> Result<()> {
        // Two distinct tail logits have the same rounded probability. Both
        // signs of zero must count as one group, including across files.
        let rows = [
            (1001., 1),
            (1000., 0),
            (0., 1),
            (-0., 0),
            (-1.5, 1),
            (-1000., 0),
            (1000., 0),
            (-1.5, 1),
        ];
        for (false_positive, false_negative) in [(1, 1), (10, 1), (1, 10), (1, 2), (2, 3)] {
            let costs = ErrorCosts {
                false_positive,
                false_negative,
            };
            let mut counts = Counts::default();
            let mut scores = Scores::<2>::default();
            for (z, y) in rows {
                counts.add(z, y);
                scores.push(z, y)?;
            }
            let (cutoff, report) = counts.select(costs, scores)?;
            let (cost, alerts, expected) = std::iter::once(None)
                .chain(rows.iter().map(|&(z, _)| Some(z)))
                .map(|min| {
                    let mut cost = 0;
                    let mut alerts = 0;
                    for (z, label) in rows {
                        let positive = min.is_some_and(|t| z >= t);
                        alerts += u64::from(positive);
                        if usize::from(positive) != label {
                            cost += u128::from(if positive {
                                false_positive
                            } else {
                                false_negative
                            });
                        }
                    }
                    (cost, alerts, min)
                })
                .min_by_key(|&(cost, alerts, _)| (cost, alerts))
                .unwrap();
            assert_eq!(cutoff, expected);
            assert_eq!(report.selected.total_cost, cost);
            assert_eq!(
                report.selected.true_positive + report.selected.false_positive,
                alerts
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_thresholds_match_rust_decisions() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Threshold.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 2025, "missing threshold fixtures");
        for line in text.lines() {
            let fields = line
                .split_ascii_whitespace()
                .map(str::parse::<u64>)
                .collect::<Result<Vec<_>, _>>()?;
            let [n, p, m, q, a, b, cost, choice] = fields[..] else {
                anyhow::bail!("malformed threshold case")
            };
            let mut counts = Counts::default();
            let mut scores: Scores = Scores::default();
            for (z, y, copies) in [(1., 0, n), (1., 1, p), (-1., 0, m), (-1., 1, q)] {
                for _ in 0..copies {
                    counts.add(z, y);
                    scores.push(z, y)?;
                }
            }
            let (cutoff, report) = counts.select(
                ErrorCosts {
                    false_positive: a.try_into()?,
                    false_negative: b.try_into()?,
                },
                scores,
            )?;
            assert_eq!(cutoff, [None, Some(1.), Some(-1.)][choice as usize]);
            assert_eq!(report.selected.total_cost, u128::from(cost));
        }
        Ok(())
    }
}
