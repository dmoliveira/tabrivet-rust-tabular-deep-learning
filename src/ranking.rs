//! Query-local ranking and bounded, stable top-k retrieval.
use crate::{Embeddings, metrics::Metrics, model};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::{cmp::Ordering, collections::BinaryHeap, mem};

/// Unflatten a pair offset within one relevance stratum. The first `prefix`
/// candidates have lower grades. See proofs/Pairs.lean.
#[cfg(feature = "train")]
fn indices(prefix: usize, offset: usize) -> (usize, usize) {
    (prefix + offset / prefix, offset % prefix)
}

/// Enumerate every unequal pair in small queries. Sample without replacement
/// from large ones: a fixed stride can silently select the same low-grade item
/// for every pair. No quadratic list of candidate pairs is constructed.
#[cfg(feature = "train")]
pub(crate) fn pairs(
    labels: &[f32],
    seed: u64,
) -> Result<impl ExactSizeIterator<Item = (usize, usize)> + use<>> {
    use rand::{SeedableRng, seq::index};
    use rand_chacha::ChaCha8Rng;
    // At most 65536 * 65535 / 2 distinct pairs, also safe on 32-bit targets.
    ensure!(labels.len() <= 65_536, "query exceeds the batch limit");
    let mut order: Vec<_> = (0..labels.len()).collect();
    order.sort_by_key(|&i| labels[i] as u8);
    let mut strata = vec![];
    let mut total = 0usize;
    let mut start = 0;
    for end in 1..=order.len() {
        if end == order.len() || labels[order[start]] != labels[order[end]] {
            if start > 0 {
                strata.push((total, start));
                total += (end - start) * start;
            }
            start = end;
        }
    }
    ensure!(
        total > 0,
        "ranking needs two different relevance levels per training query"
    );
    let count = total.min(4096);
    let selected =
        (total > count).then(|| index::sample(&mut ChaCha8Rng::seed_from_u64(seed), total, count));
    Ok((0..count).map(move |i| {
        let offset = selected.as_ref().map_or(i, |sample| sample.index(i));
        let (base, prefix) = strata[strata.partition_point(|&(n, _)| n <= offset) - 1];
        let (high, low) = indices(prefix, offset - base);
        (order[high], order[low])
    }))
}

pub(crate) struct Entry<T> {
    pub score: f64,
    pub index: u64,
    pub value: T,
}

// Keep the worst retained result at the root. Equal scores prefer earlier
// rows, including when one score is -0.0. Scores are finite on insertion.
impl<T> Ord for Entry<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .expect("finite score")
            .then_with(|| self.index.cmp(&other.index))
    }
}

impl<T> PartialOrd for Entry<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<T> PartialEq for Entry<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl<T> Eq for Entry<T> {}

pub(crate) struct TopK<T> {
    k: usize,
    rows: u64,
    heap: BinaryHeap<Entry<T>>,
}

impl<T> TopK<T> {
    pub fn new(k: usize) -> Result<Self> {
        ensure!((1..=65_536).contains(&k), "top-k must be 1..65536");
        Ok(Self {
            k,
            rows: 0,
            heap: BinaryHeap::new(),
        })
    }

    pub fn add(&mut self, score: f64, value: T) -> Result<()> {
        self.add_with(score, || value)
    }

    /// Clone variable-length keys only for candidates that enter the heap.
    pub fn add_with(&mut self, score: f64, value: impl FnOnce() -> T) -> Result<()> {
        ensure!(score.is_finite(), "non-finite ranking score");
        let index = self.rows;
        self.rows += 1;
        // Later rows cannot displace an earlier equal score.
        if self.heap.len() == self.k && self.heap.peek().is_some_and(|worst| score <= worst.score) {
            return Ok(());
        }
        let entry = Entry {
            score,
            index,
            value: value(),
        };
        if self.heap.len() < self.k {
            self.heap.push(entry);
        } else if let Some(mut worst) = self.heap.peek_mut() {
            *worst = entry;
        }
        Ok(())
    }

    pub fn take(&mut self) -> Vec<Entry<T>> {
        self.rows = 0;
        mem::take(&mut self.heap).into_sorted_vec()
    }
}

/// Return zero-based indices, best first, retaining only k scores in memory.
/// Equal scores preserve input order.
///
/// ```
/// assert_eq!(tabrivet::ranking::top_k(&[1., 5., 5., 2.], 2).unwrap(), [1, 2]);
/// ```
pub fn top_k(scores: &[f64], k: usize) -> Result<Vec<usize>> {
    let mut top = TopK::new(k)?;
    for &score in scores {
        top.add(score, ())?;
    }
    Ok(top.take().into_iter().map(|e| e.index as usize).collect())
}

/// Find the most similar nonzero embeddings by cosine. Accepts an iterator
/// so a caller can scan a catalog in batches. Returns (index, similarity).
pub fn neighbors(
    query: &[f32],
    catalog: impl IntoIterator<Item = impl AsRef<[f32]>>,
    k: usize,
) -> Result<Vec<(u64, f64)>> {
    let mut top = TopK::new(k)?;
    let scale = norm(query)?;
    for item in catalog {
        let vector = item.as_ref();
        ensure!(vector.len() == query.len(), "embedding width mismatch");
        top.add(cosine(query, scale, vector, norm(vector)?), ())?;
    }
    Ok(top.take().into_iter().map(|e| (e.index, e.score)).collect())
}

pub(crate) fn norm(vector: &[f32]) -> Result<f64> {
    let n = vector
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    ensure!(
        n.is_finite() && n > 0.,
        "expected a finite, nonzero embedding"
    );
    Ok(n)
}

pub(crate) fn cosine(query: &[f32], scale: f64, vector: &[f32], n: f64) -> f64 {
    let dot: f64 = vector
        .iter()
        .zip(query)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    (dot / (n * scale)).clamp(-1., 1.)
}

/// Exact cosine search over a reusable, in-memory catalog. Precomputes norms
/// once; each query scans the catalog with a bounded top-k heap per shard.
/// For a one-off search over a stream, use [`neighbors`] instead.
pub struct CosineIndex {
    vectors: Vec<f32>,
    norms: Vec<f64>,
    width: usize,
    pool: model::Pool,
}

impl CosineIndex {
    /// Take the contiguous result of [`crate::Predictor::embed_batch`] without copying it.
    pub fn from_embeddings(batch: Embeddings) -> Result<Self> {
        let width = batch.width();
        let norms = batch.rows().map(norm).collect::<Result<_>>()?;
        Ok(Self {
            vectors: batch.into_flat(),
            norms,
            width,
            pool: None,
        })
    }

    /// Build a catalog in iteration order, validating each vector once.
    pub fn new(rows: impl IntoIterator<Item = impl AsRef<[f32]>>) -> Result<Self> {
        let mut vectors = vec![];
        let mut norms = vec![];
        let mut width = 0;
        for row in rows {
            let vector = row.as_ref();
            ensure!(
                width == 0 || vector.len() == width,
                "embedding width mismatch"
            );
            norms.push(norm(vector)?);
            width = vector.len();
            vectors.extend_from_slice(vector);
        }
        ensure!(!norms.is_empty(), "empty embedding catalog");
        Ok(Self {
            vectors,
            norms,
            width,
            pool: None,
        })
    }

    /// Allocate an isolated CPU pool for repeated lookups, or use 1 for serial.
    pub fn with_threads(mut self, threads: usize) -> Result<Self> {
        self.pool = model::pool(threads)?;
        Ok(self)
    }

    /// Return `(row index, cosine)` in descending similarity, with input order
    /// breaking ties regardless of scheduling or thread count.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(usize, f64)>> {
        ensure!(query.len() == self.width, "embedding width mismatch");
        let scale = norm(query)?;
        let mut merged = TopK::new(k)?;
        let rows = self.norms.len();
        let scan = |range: std::ops::Range<usize>| -> Result<Vec<Entry<usize>>> {
            let mut top = TopK::new(k)?;
            for i in range {
                let v = &self.vectors[i * self.width..(i + 1) * self.width];
                top.add(cosine(query, scale, v, self.norms[i]), i)?;
            }
            Ok(top.take())
        };
        let best = if let Some(pool) = &self.pool
            && rows >= 256
        {
            let workers = pool
                .current_num_threads()
                .min(rows / 128)
                .min((1 << 20) / k);
            let parts = pool.install(|| {
                (0..workers)
                    .into_par_iter()
                    .map(|i| scan(model::shard(rows, workers, i)))
                    .collect::<Result<Vec<_>>>()
            })?;
            // Indexed iteration preserves shard order, including at the k-th tie.
            for item in parts.into_iter().flatten() {
                merged.add(item.score, item.value)?;
            }
            merged.take()
        } else {
            scan(0..rows)?
        };
        Ok(best.into_iter().map(|e| (e.value, e.score)).collect())
    }
}

/// One candidate returned by [`crate::Predictor::neighbors_csv`].
#[derive(Debug, serde::Serialize)]
pub struct Neighbor {
    /// Zero-based row index, excluding the header.
    pub index: u64,
    pub item: String,
    pub cosine: f64,
}

pub(crate) struct RankMetrics {
    predicted: TopK<f32>,
    ideal: TopK<f32>,
    rows: u64,
    groups: u64,
    skipped: u64,
    ndcg: f64,
    mrr: f64,
}

/// Evaluate external scores with the same NDCG@10, MRR@10 and stable tie
/// handling as [`crate::Predictor::evaluate`]. Supply `(group, relevance,
/// score)` in ascending group order. Larger scores rank first. Only the
/// current key and two top-ten lists are retained.
///
/// ```
/// use tabrivet::ranking::evaluate_scores;
/// let metrics = evaluate_scores([("a", 0, 0.2), ("a", 2, 0.8), ("b", 1, -1.)])?;
/// assert_eq!(metrics.score(), 0.); // 1 - NDCG@10
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn evaluate_scores<G: AsRef<str>>(
    rows: impl IntoIterator<Item = (G, u8, f32)>,
) -> Result<Metrics> {
    let mut metrics = RankMetrics::new()?;
    let mut previous = String::new();
    for (group, grade, score) in rows {
        let key = group.as_ref().trim();
        ensure!(
            (1..=256).contains(&key.len()),
            "expected a group of 1..256 bytes"
        );
        ensure!(key >= previous.as_str(), "groups must be sorted");
        ensure!(grade <= 31, "expected relevance in 0..31");
        ensure!(score.is_finite(), "expected a finite score");
        let changed = key != previous;
        metrics.add(changed, grade.into(), score)?;
        if changed {
            key.clone_into(&mut previous);
        }
    }
    metrics.finish()
}

impl RankMetrics {
    pub fn new() -> Result<Self> {
        Ok(Self {
            predicted: TopK::new(10)?,
            ideal: TopK::new(10)?,
            rows: 0,
            groups: 0,
            skipped: 0,
            ndcg: 0.,
            mrr: 0.,
        })
    }

    pub fn add(&mut self, new_group: bool, label: f32, score: f32) -> Result<()> {
        if new_group && self.rows != 0 {
            self.flush();
        }
        self.rows += 1;
        self.predicted.add(score.into(), label)?;
        self.ideal.add(label.into(), label)
    }

    fn flush(&mut self) {
        let dcg = |entries: &[Entry<f32>]| {
            entries
                .iter()
                .enumerate()
                .map(|(i, e)| (2f64.powi(e.value as i32) - 1.) / ((i + 2) as f64).log2())
                .sum::<f64>()
        };
        let predicted = self.predicted.take();
        let ideal = dcg(&self.ideal.take());
        self.groups += 1;
        if ideal == 0. {
            self.skipped += 1;
        } else {
            self.ndcg += (dcg(&predicted) / ideal).min(1.);
            if let Some(i) = predicted.iter().position(|p| p.value > 0.) {
                self.mrr += 1. / (i + 1) as f64;
            }
        }
    }

    pub fn finish(mut self) -> Result<Metrics> {
        self.flush();
        let evaluated = (self.groups - self.skipped) as f64;
        ensure!(
            evaluated > 0.,
            "ranking evaluation needs at least one positive relevance"
        );
        Ok(Metrics::Ranking {
            rows: self.rows,
            groups: self.groups,
            skipped_zero_gain: self.skipped,
            ndcg_at_10: self.ndcg / evaluated,
            mrr_at_10: self.mrr / evaluated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_scores_use_query_order_and_reject_invalid_inputs() -> Result<()> {
        let scores = evaluate_scores([("a", 0, 0.), ("b", 0, 1.), (" b ", 1, 1.), ("c", 2, -2.)])?;
        let Metrics::Ranking {
            groups,
            skipped_zero_gain,
            ndcg_at_10,
            mrr_at_10,
            ..
        } = scores
        else {
            unreachable!()
        };
        assert_eq!((groups, skipped_zero_gain, mrr_at_10), (3, 1, 0.75));
        assert!((ndcg_at_10 - (1. + 3f64.log2().recip()) / 2.).abs() < 1e-12);
        assert!(evaluate_scores([("b", 1, 0.), ("a", 2, 0.)]).is_err());
        for bad in [(" ", 1, 0.), ("q", 32, 1.), ("q", 2, f32::NAN)] {
            assert!(evaluate_scores([bad]).is_err());
        }
        Ok(())
    }

    #[test]
    fn hand_worked_groups_ties_and_zero_gain() -> Result<()> {
        let mut report = RankMetrics::new()?;
        // Tied scores keep the irrelevant row first. DCG = 3/log2(3).
        report.add(true, 0., 0.5)?;
        report.add(false, 2., 0.5)?;
        report.add(true, 0., 10.)?;
        report.add(true, 1., 2.)?;
        let Metrics::Ranking {
            rows,
            groups,
            skipped_zero_gain,
            ndcg_at_10,
            mrr_at_10,
        } = report.finish()?
        else {
            unreachable!()
        };
        assert_eq!((rows, groups, skipped_zero_gain), (4, 3, 1));
        assert!((ndcg_at_10 - (1. + 1. / 3f64.log2()) / 2.).abs() < 1e-12);
        assert_eq!(mrr_at_10, 0.75);
        Ok(())
    }

    #[test]
    fn retrieval_handles_ties_outliers_and_bad_dimensions() -> Result<()> {
        assert_eq!(top_k(&[0., -0., -20., 1., 0.], 3)?, [3, 0, 1]);
        assert!(top_k(&[f64::NAN], 1).is_err());
        assert!(top_k(&[0.], 0).is_err());
        let results = neighbors(&[1., 0.], [[-1., 0.], [4., 0.], [0., 1.]], 2)?;
        assert_eq!(results, [(1, 1.), (2, 0.)]);
        assert!(neighbors(&[1.], [[1., 2.]], 1).is_err());
        assert!(neighbors(&[1.], [[0.]], 1).is_err());
        Ok(())
    }

    #[test]
    fn parallel_catalog_matches_streaming_search_across_ties() -> Result<()> {
        let rows: Vec<_> = (0..1031).map(|i| [1., (i % 17) as f32 - 8.]).collect();
        let query = [1., 0.];
        let index = CosineIndex::new(&rows)?.with_threads(4)?;
        for k in [1, 64, 1032] {
            let expected: Vec<_> = neighbors(&query, &rows, k)?
                .into_iter()
                .map(|(i, s)| (i as usize, s))
                .collect();
            assert_eq!(index.search(&query, k)?, expected);
        }
        assert!(index.search(&[1.], 1).is_err());
        assert!(CosineIndex::new([[0., 0.]]).is_err());
        Ok(())
    }

    #[cfg(feature = "train")]
    #[test]
    fn only_distinct_within_query_pairs_are_selected_with_a_hard_cap() -> Result<()> {
        use std::collections::BTreeSet;
        let labels = [2., 1., 0., 2., 1.];
        let all = (0..labels.len())
            .flat_map(|i| (0..labels.len()).map(move |j| (i, j)))
            .filter(|&(i, j)| labels[i] > labels[j])
            .collect::<BTreeSet<_>>();
        assert_eq!(pairs(&labels, 0)?.collect::<BTreeSet<_>>(), all);
        assert!(pairs(&[1., 1.], 0).is_err());
        let large: Vec<_> = (0..65_536).map(|i| (i % 32) as f32).collect();
        let selected = pairs(&large, 42)?.collect::<BTreeSet<_>>();
        assert_eq!(selected.len(), 4096);
        assert!(selected.iter().all(|&(i, j)| large[i] > large[j]));
        let mut balanced = vec![0.; 8192];
        balanced[4096..].fill(1.);
        let sample = |seed| -> Result<Vec<_>> { Ok(pairs(&balanced, seed)?.collect()) };
        let first = sample(11)?;
        assert_eq!(first, sample(11)?);
        assert_ne!(first, sample(12)?);
        assert!(first.iter().map(|p| p.1).collect::<BTreeSet<_>>().len() > 2000);
        Ok(())
    }

    #[cfg(feature = "train")]
    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_pair_spec_matches_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Pairs.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 675, "incomplete pair fixture");
        for line in text.lines() {
            let values = line
                .split_ascii_whitespace()
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            let [prefix, offset, high, low] = values[..] else {
                anyhow::bail!("malformed pair fixture")
            };
            assert_eq!(indices(prefix, offset), (high, low));
        }
        Ok(())
    }
}
