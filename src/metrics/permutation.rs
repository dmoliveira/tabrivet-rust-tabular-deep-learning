//! Held-out sensitivity to breaking input associations with the label.
//! Sample globally for ordinary tasks, and never swap rows across queries.
mod groups;
#[cfg(all(test, feature = "train", not(feature = "torch")))]
mod lean;
use super::{Accumulator, Channels, Metrics, Network, Profile, channels, data};
use crate::config::MAX_BATCH_BYTES;
use anyhow::{Result, ensure};
pub use groups::{GroupedPermutationImportance, PermutationGroupEffect};
use rand::{RngExt, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::path::Path;

/// Shared settings for [`crate::Predictor::permutation_importance`] and
/// [`crate::Predictor::grouped_permutation_importance`].
#[derive(Clone, Copy, Debug)]
pub struct PermutationOptions {
    /// Number of shuffles per input or feature group, 1–100.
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
        for (i, (x, &y)) in batch.x.chunks_exact(width).zip(&batch.y).enumerate() {
            seen += 1;
            if sample.y.len() < limit {
                sample.x.extend_from_slice(x);
                sample.y.push(y);
                if let Some(&offset) = batch.offsets.get(i) {
                    sample.offsets.push(offset);
                }
            } else {
                let index = rng.random_range(0..seen);
                if index < limit as u64 {
                    let index = index as usize;
                    let start = index * width;
                    sample.x[start..start + width].copy_from_slice(x);
                    sample.y[index] = y;
                    if let Some(&offset) = batch.offsets.get(i) {
                        sample.offsets[index] = offset;
                    }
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
    ranking: Option<RankCache>,
}

/// One original logit per candidate in the current query. Compact changed
/// rows into one scoring batch, then restore input order *before* breaking ties.
/// Only the native row kernel is independent of GEMM tile shape and position.
#[derive(Default)]
struct RankCache {
    original: Vec<f32>,
    positions: Vec<usize>,
    scores: Vec<f32>,
}

impl RankCache {
    // Complete encoded spans matter: zero and a missing value can have
    // the same standardized value but different missing bits.
    fn constant(rows: &[f32], width: usize, columns: &[Channels]) -> bool {
        let (first, rest) = rows.split_at(width);
        rest.chunks_exact(width)
            .all(|row| columns.iter().all(|col| col.same(first, row)))
    }

    fn shuffled(
        &mut self,
        net: &Network,
        scratch: &mut Vec<f32>,
        block: &data::Batch,
        start: usize,
        columns: &[Channels],
        donors: &[usize],
    ) -> Result<&[f32]> {
        let width = block.x.len() / block.y.len();
        let rows = block.x[start * width..].chunks_exact(width);
        scratch.clear();
        scratch.reserve(donors.len() * width);
        self.positions.clear();
        for (i, (row, &from)) in rows.zip(donors).enumerate() {
            let donor = &block.x[from * width..];
            if columns.iter().all(|col| col.same(row, donor)) {
                continue;
            }
            self.positions.push(i);
            let offset = scratch.len();
            scratch.extend_from_slice(row);
            for &col in columns {
                col.replace(&mut scratch[offset..], donor);
            }
        }
        let original = &self.original[start..start + donors.len()];
        if self.positions.is_empty() {
            return Ok(original);
        }
        let changed = net.score(scratch, self.positions.len())?;
        if changed.len() == donors.len() {
            self.scores = changed;
            return Ok(&self.scores);
        }
        self.scores.clear();
        self.scores.extend_from_slice(original);
        for (&i, score) in self.positions.iter().zip(changed) {
            self.scores[i] = score;
        }
        Ok(&self.scores)
    }
}

impl Scorer<'_> {
    fn add(
        &mut self,
        stats: &mut Accumulator,
        block: &data::Batch,
        change: Option<(&[Channels], &[usize])>,
    ) -> Result<()> {
        let width = self.width;
        for (i, input) in block.x.chunks(self.size * width).enumerate() {
            let start = i * self.size;
            let rows = input.len() / width;
            let end = start + rows;
            let groups = if block.new_group.is_empty() {
                &[][..]
            } else {
                &block.new_group[start..end]
            };
            let labels = &block.y[start..end];
            if let Some(rank) = &mut self.ranking {
                let fresh;
                let scores = if let Some((cols, order)) = change {
                    rank.shuffled(
                        self.net,
                        &mut self.scratch,
                        block,
                        start,
                        cols,
                        &order[start..end],
                    )?
                } else {
                    fresh = self.net.score(input, rows)?;
                    if start == 0 {
                        rank.original.clear();
                    }
                    rank.original.extend_from_slice(&fresh);
                    &fresh
                };
                stats.add_rows(self.profile, labels, groups, &[], scores)?;
                continue;
            }
            let x = if let Some((cols, order)) = change {
                self.scratch.clear();
                self.scratch.extend_from_slice(input);
                for (dest, &from) in self.scratch.chunks_exact_mut(width).zip(&order[start..end]) {
                    let donor = &block.x[from * width..];
                    for &col in cols {
                        col.replace(dest, donor);
                    }
                }
                &self.scratch[..]
            } else {
                input
            };
            let offsets = block.offsets.get(start..end).unwrap_or_default();
            stats.score_rows(self.net, self.profile, x, labels, groups, offsets)?;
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
    let (names, sets): (Vec<_>, Vec<_>) = channels(profile)
        .map(|(name, column)| (name, [column]))
        .unzip();
    let measured = measure(net, profile, path, size, options, &sets)?;
    let mut features = names
        .into_iter()
        .zip(measured.effects)
        .map(|(name, changes)| {
            let (loss_increase, stddev) = summarize(&changes);
            PermutationEffect {
                feature: name.to_owned(),
                loss_increase,
                stddev,
            }
        })
        .collect::<Vec<_>>();
    features.sort_by(|a, b| b.loss_increase.total_cmp(&a.loss_increase));
    Ok(PermutationImportance {
        rows_seen: measured.rows_seen,
        seed: options.seed,
        repeats: options.repeats,
        baseline: measured.baseline,
        features,
    })
}

pub(crate) fn grouped_permutation_importance(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
    options: PermutationOptions,
    groups: &[&[&str]],
) -> Result<GroupedPermutationImportance> {
    let sets = groups::resolve(profile, groups)?;
    let measured = measure(net, profile, path, size, options, &sets)?;
    let mut groups = groups
        .iter()
        .zip(measured.effects)
        .map(|(names, per_shuffle)| {
            let (loss_increase, stddev) = summarize(&per_shuffle);
            PermutationGroupEffect {
                features: names.iter().map(|s| (*s).to_owned()).collect(),
                loss_increase,
                stddev,
                per_shuffle,
            }
        })
        .collect::<Vec<_>>();
    groups.sort_by(|a, b| b.loss_increase.total_cmp(&a.loss_increase));
    Ok(GroupedPermutationImportance {
        rows_seen: measured.rows_seen,
        seed: options.seed,
        repeats: options.repeats,
        baseline: measured.baseline,
        groups,
    })
}

struct Measurements {
    rows_seen: u64,
    baseline: Metrics,
    // Keep one vector per set so the grouped report can take ownership.
    effects: Vec<Vec<f64>>,
}

fn summarize(scores: &[f64]) -> (f64, f64) {
    let mean = scores.iter().sum::<f64>() / scores.len() as f64;
    let variance = scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / scores.len() as f64;
    (mean, variance.sqrt())
}

fn measure(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
    options: PermutationOptions,
    sets: &[impl AsRef<[Channels]>],
) -> Result<Measurements> {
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
    let max = (MAX_BATCH_BYTES / 4 / (width + 1 + profile.offset_words())).min(65_536);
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
        ranking: (grouped && cfg!(not(feature = "torch"))).then(RankCache::default),
    };
    let mut baseline = Accumulator::new(profile)?;
    let mut effects = vec![vec![0.; repeats]; sets.len()];
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(1);
    let mut order = Vec::new();
    let mut varying = (0..sets.len()).collect::<Vec<_>>();
    let mut measure = |block: &data::Batch| -> Result<()> {
        scorer.add(&mut baseline, block, None)?;
        if let Accumulator::Ranking(stats) = &mut baseline {
            let Some(ndcg) = stats.finish_query() else {
                return Ok(()); // Count zero-gain queries, but don't draw donors.
            };
            if scorer.ranking.is_some() {
                varying.clear();
                for (i, cols) in sets.iter().enumerate() {
                    if RankCache::constant(&block.x, width, cols.as_ref()) {
                        // Every permutation leaves this query unchanged. Add
                        // its contribution in the original floating-point order.
                        for value in &mut effects[i] {
                            *value += ndcg;
                        }
                    } else {
                        varying.push(i);
                    }
                }
            }
        }
        for repeat in 0..repeats {
            // Even a wholly constant query consumes its draws: changing the
            // requested sets must never change the next query's donors.
            order.clear();
            order.extend(0..block.y.len());
            order.shuffle(&mut rng);
            for &i in &varying {
                let (cols, values) = (sets[i].as_ref(), &mut effects[i]);
                let mut stats = Accumulator::new(profile)?;
                scorer.add(&mut stats, block, Some((cols, &order)))?;
                values[repeat] += match stats.finish()? {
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
    for scores in &mut effects {
        for score in scores {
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
    }
    Ok(Measurements {
        rows_seen,
        baseline,
        effects,
    })
}
