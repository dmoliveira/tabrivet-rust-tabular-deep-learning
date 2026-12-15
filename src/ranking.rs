//! Query-local ranking and bounded, stable top-k retrieval.
use crate::{Embeddings, metrics::Metrics, model};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::{cmp::Ordering, collections::BinaryHeap, mem};

mod batch;
mod discovery;
mod diversity;
mod exposure;
mod interleave;
mod quantized;
mod report;
mod sampling;
mod scores;
mod swap;
pub use discovery::{DiscoveryAtK, DiscoveryReport, report_discovery, report_discovery_by_query};
pub use diversity::{Diversifier, Overlap};
pub use exposure::{ExposureAtK, RecommendationReport, report_recommendations};
pub(crate) use interleave::Slots;
pub use interleave::interleave_lists;
pub(crate) use report::RankMetrics;
pub use report::{
    RankingAtK, RankingReport, report_scores, report_shortlists, report_shortlists_by_query,
};
pub use sampling::sample_unseen;
pub use scores::{RankingCsv, RankingCsvReport, RankingScores};
#[cfg(feature = "train")]
pub(crate) use swap::swap_gradient;
pub use swap::{RankNetPair, RankNetQuery, ranknet_pairs};

/// Maximum number of unequal-grade pairs used by one RankNet update.
/// Above this limit the trainer samples uniformly without replacement.
pub const PAIRS_PER_QUERY: usize = 4096;

pub(crate) fn pair_seed(seed: u64, completed_updates: u64) -> u64 {
    seed.wrapping_add(completed_updates)
}

/// Unflatten a pair offset within one relevance stratum. The first `prefix`
/// candidates have lower grades. See proofs/Pairs.lean.
fn indices(prefix: usize, offset: usize) -> (usize, usize) {
    (prefix + offset / prefix, offset % prefix)
}

/// Enumerate every unequal pair in small queries. Sample without replacement
/// from large ones: a fixed stride can silently select the same low-grade item
/// for every pair. No quadratic list of candidate pairs is constructed.
pub(crate) fn pairs(
    labels: &[f32],
    seed: u64,
) -> Result<impl ExactSizeIterator<Item = (usize, usize)> + use<>> {
    use rand::{SeedableRng, seq::index};
    use rand_chacha::ChaCha8Rng;
    ensure!(labels.len() <= 65_536, "query exceeds the batch limit");
    // Stable counting sort: the order within a grade matters for both the
    // sample offsets and the order of floating-point gradient additions.
    let mut cursor = [0usize; 32];
    for &label in labels {
        let grade = label as u8;
        ensure!(
            grade < 32 && f32::from(grade) == label,
            "expected integer relevance 0..31"
        );
        cursor[grade as usize] += 1;
    }
    // At most 31 nonempty products plus a sentinel. Even C(65536, 2)
    // fits a 32-bit usize. Only the zero-based row IDs narrow to u16.
    let mut strata = [(usize::MAX, 0); 32];
    let (mut used, mut total, mut start) = (0, 0, 0);
    for slot in &mut cursor {
        let width = *slot;
        *slot = start;
        if width > 0 && start > 0 {
            strata[used] = (total, start);
            used += 1;
            total += width * start;
        }
        start += width;
    }
    ensure!(
        total > 0,
        "ranking needs two different relevance levels per training query"
    );
    let mut order = vec![0u16; labels.len()];
    for (i, &label) in labels.iter().enumerate() {
        let slot = &mut cursor[label as usize];
        order[*slot] = i as u16;
        *slot += 1;
    }
    let count = total.min(PAIRS_PER_QUERY);
    let selected =
        (total > count).then(|| index::sample(&mut ChaCha8Rng::seed_from_u64(seed), total, count));
    let (mut next, mut prefix, mut high, mut low) = (0, 0, 0, 0);
    Ok((0..count).map(move |i| {
        let (h, l) = if let Some(sample) = &selected {
            let offset = sample.index(i);
            let j = strata[..used].partition_point(|&(base, _)| base <= offset);
            let (base, p) = strata[j - 1];
            indices(p, offset - base)
        } else {
            // Consecutive offsets need no search or division. Walk every
            // lower row for this high row before advancing to the next.
            if i == strata[next].0 {
                prefix = strata[next].1;
                high = prefix;
                next += 1;
            }
            let pair = (high, low);
            low += 1;
            if low == prefix {
                low = 0;
                high += 1;
            }
            pair
        };
        (usize::from(order[h]), usize::from(order[l]))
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
        check_k(k)?;
        Ok(Self {
            k,
            rows: 0,
            heap: BinaryHeap::new(),
        })
    }

    /// A long-lived caller can pay for all `k` slots once, even if
    /// the first query happens to be shorter than the next one.
    pub(crate) fn reserved(k: usize) -> Result<Self> {
        let mut top = Self::new(k)?;
        top.heap.reserve_exact(k);
        Ok(top)
    }

    pub(crate) fn buffer_bytes(&self) -> usize {
        self.heap.capacity() * size_of::<Entry<T>>()
    }

    pub(crate) fn clear(&mut self) {
        self.heap.clear();
        self.rows = 0;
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

    /// Reuse the backing allocation when processing many consecutive queries.
    pub(crate) fn with_sorted<R>(&mut self, read: impl FnOnce(&[Entry<T>]) -> R) -> R {
        let mut entries = self.take();
        let result = read(&entries);
        entries.clear();
        self.heap = BinaryHeap::from(entries);
        result
    }
}

pub(crate) fn check_k(k: usize) -> Result<()> {
    ensure!((1..=65_536).contains(&k), "top-k must be 1..65536");
    Ok(())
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
    similarity(dot(query, vector), scale, n)
}

fn dot(query: &[f32], vector: &[f32]) -> f64 {
    vector
        .iter()
        .zip(query)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

fn similarity(dot: f64, scale: f64, n: f64) -> f64 {
    (dot / (n * scale)).clamp(-1., 1.)
}

/// Coordinate storage for cosine search. Does not affect the neural network,
/// its output head, or the original embeddings returned by the predictor.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum IndexPrecision {
    /// Keep the original float32 coordinates. Exact search with float64 dots.
    #[default]
    F32,
    /// Approximate cosine: round each catalog and query row to signed bytes.
    /// See [`CosineIndex::quantized`] for the rule and limits.
    Int8,
}

impl IndexPrecision {
    /// Logical bytes for one vector and its norm. Excludes IDs and labels.
    pub fn row_bytes(self, width: usize) -> Result<usize> {
        ensure!(width > 0, "expected a positive embedding width");
        let bytes = match self {
            Self::F32 => size_of::<f32>(),
            Self::Int8 => {
                ensure!(
                    width <= quantized::MAX_WIDTH,
                    "int8 search supports up to 65536 coordinates"
                );
                size_of::<i8>()
            }
        };
        width
            .checked_mul(bytes)
            .and_then(|n| n.checked_add(size_of::<f64>()))
            .context("index row size overflow")
    }
}

enum Coordinates {
    F32(Vec<f32>),
    Int8(Vec<i8>),
}

/// Cosine search over a reusable, in-memory catalog. Exact by default;
/// [`Self::quantized`] opts into approximate scores. Both scan every row,
/// precompute norms once and use bounded top-k heaps.
/// For many queries use [`Self::search_batch`] or [`Self::search_each`].
/// For item-to-item recommendations use [`Self::related_each`] to skip self.
/// For a one-off search over a stream, use [`neighbors`] instead.
pub struct CosineIndex {
    vectors: Coordinates,
    norms: Vec<f64>,
    width: usize,
    pool: model::Pool,
}

// Build from a stream without ever accumulating a float32 catalog for int8.
// Only finish can hand out a searchable, nonempty index.
pub(crate) struct IndexBuilder(CosineIndex);

impl IndexBuilder {
    pub fn new(width: usize, precision: IndexPrecision, pool: model::Pool) -> Result<Self> {
        precision.row_bytes(width)?;
        Ok(Self(CosineIndex {
            vectors: match precision {
                IndexPrecision::F32 => Coordinates::F32(Vec::new()),
                IndexPrecision::Int8 => Coordinates::Int8(Vec::new()),
            },
            norms: Vec::new(),
            width,
            pool,
        }))
    }

    fn push(&mut self, row: &[f32]) -> Result<()> {
        let index = &mut self.0;
        ensure!(row.len() == index.width, "embedding width mismatch");
        index.norms.try_reserve(1)?;
        let n = match &mut index.vectors {
            Coordinates::F32(v) => {
                let n = norm(row)?;
                v.try_reserve(row.len())?;
                v.extend_from_slice(row);
                n
            }
            Coordinates::Int8(v) => quantized::append(row, v)?,
        };
        index.norms.push(n);
        Ok(())
    }

    pub fn append(&mut self, batch: Embeddings) -> Result<()> {
        let index = &mut self.0;
        ensure!(batch.width() == index.width, "embedding width mismatch");
        index.norms.try_reserve(batch.shape().0)?;
        match &mut index.vectors {
            Coordinates::F32(v) => {
                for row in batch.rows() {
                    index.norms.push(norm(row)?);
                }
                if v.is_empty() {
                    *v = batch.into_flat();
                } else {
                    v.try_reserve(batch.as_flat().len())?;
                    v.extend_from_slice(batch.as_flat());
                }
            }
            Coordinates::Int8(v) => {
                v.try_reserve(batch.as_flat().len())?;
                for row in batch.rows() {
                    index.norms.push(quantized::append(row, v)?);
                }
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<CosineIndex> {
        ensure!(!self.0.norms.is_empty(), "empty embedding catalog");
        Ok(self.0)
    }
}

impl CosineIndex {
    /// Take the contiguous result of [`crate::Predictor::embed_batch`] without copying it.
    pub fn from_embeddings(batch: Embeddings) -> Result<Self> {
        Self::from_batch(batch, None, IndexPrecision::F32)
    }

    pub(crate) fn from_batch(
        batch: Embeddings,
        pool: model::Pool,
        precision: IndexPrecision,
    ) -> Result<Self> {
        let mut builder = IndexBuilder::new(batch.width(), precision, pool)?;
        builder.append(batch)?;
        builder.finish()
    }

    /// Number of catalog rows and coordinates per row.
    pub fn shape(&self) -> (usize, usize) {
        (self.norms.len(), self.width)
    }

    /// Coordinate encoding used for both catalog and query vectors.
    pub fn precision(&self) -> IndexPrecision {
        match self.vectors {
            Coordinates::F32(_) => IndexPrecision::F32,
            Coordinates::Int8(_) => IndexPrecision::Int8,
        }
    }

    /// Logical bytes in the stored coordinates and float64 norms. Excludes
    /// spare capacity, thread pools, external IDs and search scratch.
    pub fn storage_bytes(&self) -> usize {
        let bytes = match &self.vectors {
            Coordinates::F32(v) => size_of_val(v.as_slice()),
            Coordinates::Int8(v) => size_of_val(v.as_slice()),
        };
        bytes + size_of_val(self.norms.as_slice())
    }

    /// Build an exact catalog in iteration order, validating each vector once.
    pub fn new(rows: impl IntoIterator<Item = impl AsRef<[f32]>>) -> Result<Self> {
        Self::from_rows(rows, IndexPrecision::F32)
    }

    /// Store one signed byte per coordinate and one float64 norm per row.
    /// Both catalog and query rows are rounded independently:
    /// `round(127 × x / max_abs_in_row)` in float64, halfway away from zero.
    /// A row must be finite, nonzero and at most 65,536 coordinates wide.
    ///
    /// Scores are cosines of the rounded vectors. Compression can change
    /// scores, ties and which neighbors are returned. Compare against
    /// [`Self::new`] on validation queries before choosing a precision.
    ///
    /// ```
    /// use tabrivet::ranking::CosineIndex;
    /// let rows = [[1., 0.001], [1., 0.], [0., -1.]];
    /// let index = CosineIndex::quantized(rows)?;
    /// assert_eq!(index.storage_bytes(), 3 * (2 + 8));
    /// // Rounding makes the first two rows tie. Earlier rows win.
    /// assert_eq!(index.search(&[1., 0.], 1)?, [(0, 1.)]);
    /// assert_eq!(CosineIndex::new(rows)?.search(&[1., 0.], 1)?, [(1, 1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn quantized(rows: impl IntoIterator<Item = impl AsRef<[f32]>>) -> Result<Self> {
        Self::from_rows(rows, IndexPrecision::Int8)
    }

    fn from_rows(
        rows: impl IntoIterator<Item = impl AsRef<[f32]>>,
        precision: IndexPrecision,
    ) -> Result<Self> {
        let mut rows = rows.into_iter().peekable();
        let width = rows
            .peek()
            .context("empty embedding catalog")?
            .as_ref()
            .len();
        let mut builder = IndexBuilder::new(width, precision, None)?;
        for row in rows {
            builder.push(row.as_ref())?;
        }
        builder.finish()
    }

    /// Allocate an isolated CPU pool for repeated lookups, or use 1 for serial.
    pub fn with_threads(mut self, threads: usize) -> Result<Self> {
        self.pool = model::pool(threads)?;
        Ok(self)
    }

    fn scan<T>(
        &self,
        catalog: &[T],
        query: &[T],
        scale: f64,
        range: std::ops::Range<usize>,
        top: &mut TopK<usize>,
        dot: impl Fn(&[T], &[T]) -> f64,
    ) -> Result<()> {
        let start = range.start;
        let part = &catalog[range.start * self.width..range.end * self.width];
        for (i, (v, &n)) in part
            .chunks_exact(self.width)
            .zip(&self.norms[range])
            .enumerate()
        {
            top.add(similarity(dot(query, v), scale, n), start + i)?;
        }
        Ok(())
    }

    /// Return `(row index, cosine)` in descending similarity, with input order
    /// breaking ties regardless of scheduling or thread count.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(usize, f64)>> {
        ensure!(query.len() == self.width, "embedding width mismatch");
        match &self.vectors {
            Coordinates::F32(v) => self.search_one(v, query, norm(query)?, k, dot),
            Coordinates::Int8(v) => {
                let mut codes = Vec::new();
                let scale = quantized::append(query, &mut codes)?;
                self.search_one(v, &codes, scale, k, quantized::dot)
            }
        }
    }

    fn search_one<T: Sync>(
        &self,
        catalog: &[T],
        query: &[T],
        scale: f64,
        k: usize,
        dot: impl Fn(&[T], &[T]) -> f64 + Sync,
    ) -> Result<Vec<(usize, f64)>> {
        let mut merged = TopK::new(k)?;
        let rows = self.norms.len();
        let scan = |range: std::ops::Range<usize>| -> Result<Vec<Entry<usize>>> {
            let mut top = TopK::new(k)?;
            self.scan(catalog, query, scale, range, &mut top, &dot)?;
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

/// Evaluate external scores with the same NDCG@10, MRR@10 and stable tie
/// handling as [`crate::Predictor::evaluate`]. Supply `(group, relevance,
/// score)` in ascending group order. Larger scores rank first. For precision,
/// recall, MAP and hit rate at other list lengths, use [`report_scores`].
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
    Ok(report_scores(rows, &[10])?.metrics)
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
    fn pair_order_preserves_ties_grade_gaps_and_the_sampling_boundary() -> Result<()> {
        // Stable row order by grade is 1,4 | 2,3 | 0,5.
        let labels = [31., -0., 7., 7., 0., 31.];
        let expected = [
            (2, 1),
            (2, 4),
            (3, 1),
            (3, 4),
            (0, 1),
            (0, 4),
            (0, 2),
            (0, 3),
            (5, 1),
            (5, 4),
            (5, 2),
            (5, 3),
        ];
        assert!(pairs(&labels, 1)?.eq(expected));
        assert_eq!(pairs(&labels, 2)?.nth(6), Some(expected[6]));
        for bad in [32., -1., 0.5, f32::NAN, f32::INFINITY] {
            assert!(pairs(&[0., bad, 1.], 0).is_err());
        }
        // A single high row makes the expected order independent of the
        // implementation of the grade buckets and the stratum decoder.
        let mut grades = vec![0.; 4097];
        grades[0] = 1.;
        assert!(pairs(&grades, 42)?.eq((1..=4096).map(|i| (0, i))));
        grades.push(0.);
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let offsets = rand::seq::index::sample(&mut rng, 4097, 4096);
        assert!(pairs(&grades, 42)?.eq(offsets.iter().map(|i| (0, i + 1))));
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
            let [prefix, width, offset, high, low] = values[..] else {
                anyhow::bail!("malformed pair fixture")
            };
            assert_eq!(indices(prefix, offset), (high, low));
            if prefix * width <= 4096 {
                let mut grades = vec![0.; prefix + width];
                grades[prefix..].fill(31.);
                assert_eq!(pairs(&grades, 42)?.nth(offset), Some((high, low)));
            }
        }
        Ok(())
    }
}
