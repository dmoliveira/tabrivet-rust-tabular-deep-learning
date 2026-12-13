//! Held-out sensitivity to breaking one feature's association with the label.
//! Sample globally for ordinary tasks, and never swap rows across queries.
use super::{Accumulator, Channels, Metrics, Network, Profile, channels, data};
use crate::config::MAX_BATCH_BYTES;
use anyhow::{Result, ensure};
use rand::{RngExt, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::path::Path;

/// Settings for [`crate::Predictor::permutation_importance`].
#[derive(Clone, Copy, Debug)]
pub struct PermutationOptions {
    /// Number of shuffles per input, 1–100.
    pub repeats: usize,
    /// Local seed for both row selection and the independent shuffle stream.
    pub seed: u64,
    /// Ordinary tasks: cap the uniform sample. None uses up to 65,536 rows
    /// and 64 MiB of encoded rows. Ranking requires None and uses every query.
    pub sample_rows: Option<usize>,
}

impl Default for PermutationOptions {
    fn default() -> Self {
        Self {
            repeats: 5,
            seed: 42,
            sample_rows: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PermutationImportance {
    /// Rows read, including any rows outside the sample.
    pub rows_seen: u64,
    pub seed: u64,
    pub repeats: usize,
    /// Computed over exactly the same rows as each permuted score.
    pub baseline: Metrics,
    /// Sorted by descending mean loss increase.
    pub features: Vec<PermutationEffect>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PermutationEffect {
    pub feature: String,
    /// Mean increase in the validation loss across repeats.
    pub loss_increase: f64,
    /// Population standard deviation across shuffles of this fixed sample.
    pub stddev: f64,
}

// The reservoir is independent of the batch boundaries, including when the
// file is sorted by target. Replacements move the encoded row and label together.
fn sample(
    path: &Path,
    profile: &Profile,
    size: usize,
    limit: usize,
    seed: u64,
) -> Result<(u64, data::Batch)> {
    let width = profile.inputs();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut sample = data::Batch::default();
    let mut seen = 0u64;
    data::batches(path, profile, true, size, |batch| {
        for (x, &y) in batch.x.chunks_exact(width).zip(&batch.y) {
            seen += 1;
            if sample.y.len() < limit {
                sample.x.extend_from_slice(x);
                sample.y.push(y);
            } else {
                let index = rng.random_range(0..seen);
                if index < limit as u64 {
                    let index = index as usize;
                    let start = index * width;
                    sample.x[start..start + width].copy_from_slice(x);
                    sample.y[index] = y;
                }
            }
        }
        Ok(())
    })?;
    ensure!(
        seen >= 2,
        "permutation importance requires at least two rows"
    );
    Ok((seen, sample))
}

// A query can straddle any number of CSV batches. Only the current query
// needs to stay in memory. Mark the first row so RankMetrics sees boundaries.
fn queries(
    path: &Path,
    profile: &Profile,
    size: usize,
    limit: usize,
    mut measure: impl FnMut(&data::Batch) -> Result<()>,
) -> Result<u64> {
    let width = profile.inputs();
    let mut query = data::Batch::default();
    let seen = data::batches(path, profile, true, size, |batch| {
        for ((x, &y), &first) in batch
            .x
            .chunks_exact(width)
            .zip(&batch.y)
            .zip(&batch.new_group)
        {
            if first && !query.y.is_empty() {
                measure(&query)?;
                query.x.clear();
                query.y.clear();
                query.new_group.clear();
            }
            ensure!(
                query.y.len() < limit,
                "ranking query exceeds permutation limit of {limit} rows"
            );
            query.x.extend_from_slice(x);
            query.y.push(y);
            query.new_group.push(first);
        }
        Ok(())
    })?;
    measure(&query)?;
    Ok(seen)
}

struct Scorer<'a> {
    net: &'a Network,
    profile: &'a Profile,
    size: usize,
    width: usize,
    scratch: Vec<f32>,
}

impl Scorer<'_> {
    fn add(
        &mut self,
        stats: &mut Accumulator,
        block: &data::Batch,
        change: Option<(Channels, &[usize])>,
    ) -> Result<()> {
        let width = self.width;
        for (i, input) in block.x.chunks(self.size * width).enumerate() {
            let start = i * self.size;
            let rows = input.len() / width;
            let end = start + rows;
            let x = if let Some((cols, order)) = change {
                self.scratch.clear();
                self.scratch.extend_from_slice(input);
                for (dest, &from) in self.scratch.chunks_exact_mut(width).zip(&order[start..end]) {
                    cols.replace(dest, &block.x[from * width..]);
                }
                &self.scratch[..]
            } else {
                input
            };
            let groups = if block.new_group.is_empty() {
                &[][..]
            } else {
                &block.new_group[start..end]
            };
            stats.add_rows(
                self.profile,
                &block.y[start..end],
                groups,
                &self.net.score(x, rows)?,
            )?;
        }
        Ok(())
    }
}

pub(crate) fn permutation_importance(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
    options: PermutationOptions,
) -> Result<PermutationImportance> {
    let PermutationOptions {
        repeats,
        seed,
        sample_rows,
    } = options;
    ensure!((1..=100).contains(&repeats), "permutations must be 1..100");
    let grouped = profile.schema.group.is_some();
    ensure!(
        !grouped || sample_rows.is_none(),
        "sample_rows cannot split ranking queries"
    );
    let width = profile.inputs();
    let max = (MAX_BATCH_BYTES / 4 / (width + 1)).min(65_536);
    let limit = sample_rows.unwrap_or(max);
    ensure!(
        (2..=max).contains(&limit),
        "sample_rows must be 2..{max} for this model"
    );

    let mut scorer = Scorer {
        net,
        profile,
        size,
        width,
        scratch: vec![],
    };
    let mut baseline = Accumulator::new(profile)?;
    let mut effects = channels(profile)
        .map(|(name, cols)| (name, cols, vec![0.; repeats]))
        .collect::<Vec<_>>();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(1);
    let mut order = Vec::new();
    let mut measure = |block: &data::Batch| -> Result<()> {
        scorer.add(&mut baseline, block, None)?;
        if grouped && !block.y.iter().any(|&y| y > 0.) {
            return Ok(()); // The baseline counts but skips zero-gain groups.
        }
        for repeat in 0..repeats {
            order.clear();
            order.extend(0..block.y.len());
            order.shuffle(&mut rng);
            // Reuse the same permutation across features for a paired comparison.
            for (_, cols, scores) in &mut effects {
                let mut stats = Accumulator::new(profile)?;
                scorer.add(&mut stats, block, Some((*cols, &order)))?;
                scores[repeat] += match stats.finish()? {
                    Metrics::Ranking { ndcg_at_10, .. } => ndcg_at_10,
                    metric => metric.score(),
                };
            }
        }
        Ok(())
    };
    let rows_seen = if grouped {
        queries(path, profile, size, limit, measure)?
    } else {
        let (seen, rows) = sample(path, profile, size, limit, seed)?;
        measure(&rows)?;
        seen
    };
    let baseline = baseline.finish()?;
    let mut features = Vec::with_capacity(effects.len());
    for (name, _, mut scores) in effects {
        for score in &mut scores {
            *score = match baseline {
                Metrics::Ranking {
                    ndcg_at_10,
                    groups,
                    skipped_zero_gain,
                    ..
                } => ndcg_at_10 - *score / (groups - skipped_zero_gain) as f64,
                _ => *score - baseline.score(),
            };
        }
        let mean = scores.iter().sum::<f64>() / repeats as f64;
        let variance = scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / repeats as f64;
        features.push(PermutationEffect {
            feature: name.to_owned(),
            loss_increase: mean,
            stddev: variance.sqrt(),
        });
    }
    features.sort_by(|a, b| b.loss_increase.total_cmp(&a.loss_increase));
    Ok(PermutationImportance {
        rows_seen,
        seed,
        repeats,
        baseline,
        features,
    })
}
