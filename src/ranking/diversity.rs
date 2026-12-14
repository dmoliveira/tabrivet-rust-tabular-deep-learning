//! Penalize near-duplicates without requiring calibrated model scores.
use crate::{
    matrix::{CsrMatrix, DenseMatrix},
    model,
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

/// Similarity within displayed lists. Each unordered pair of positions
/// contributes once. Long lists have more pairs than short lists.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct Overlap {
    /// All queries, even those with no recommendations or no purchases.
    pub lists: u64,
    /// All pairs within those lists, including pairs without features.
    pub pairs: u64,
    /// Pairs in which at least one item has a zero vector.
    pub missing_pairs: u64,
    /// Mean of `max(0, cosine)` over pairs with two nonzero vectors.
    /// `None` when there are no such pairs. Lower means less overlap.
    pub mean_positive_cosine: Option<f64>,
}

enum Vectors<'a> {
    Dense(&'a DenseMatrix),
    Sparse(&'a CsrMatrix),
}

/// Greedily trade rank position for less overlap with earlier picks.
/// Borrow one row per item, indexed by zero-based product ID. Only the
/// incoming **order** matters, so the same rule works after retrieval,
/// RankNet or [`super::interleave_lists`].
///
/// ```
/// use tabrivet::{matrix::DenseMatrix, ranking::Diversifier};
/// // Two clocks with the same direction, then a cup.
/// let items = DenseMatrix::from_flat(2, vec![1., 0., 2., 0., 0., 1.])?;
/// let d = Diversifier::dense(&items)?;
/// let original = [0, 1, 2];
/// assert_eq!(d.rerank(&original, 2, 0)?, [0, 1]);
/// let shelf = d.rerank(&original, 2, 2)?;
/// assert_eq!(shelf, [0, 2]);
/// assert_eq!(d.report_overlap([original], 2)?.mean_positive_cosine, Some(1.));
/// assert_eq!(d.report_overlap([shelf], 2)?.mean_positive_cosine, Some(0.));
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct Diversifier<'a> {
    vectors: Vectors<'a>,
    norms: Vec<f64>,
    cache: Option<Vec<f64>>,
    pool: model::Pool,
}

// Offset of row n in the strict lower triangle. IDs are at most u32::MAX.
fn start(n: usize) -> u64 {
    let n = n as u64;
    n * n.saturating_sub(1) / 2
}

fn dot(mut a: &[(u32, f32)], mut b: &[(u32, f32)]) -> f64 {
    let mut sum = 0.;
    while let (Some(&(i, x)), Some(&(j, y))) = (a.first(), b.first()) {
        if i == j {
            sum += f64::from(x) * f64::from(y);
        }
        if i <= j {
            a = &a[1..];
        }
        if j <= i {
            b = &b[1..];
        }
    }
    sum
}

impl<'a> Diversifier<'a> {
    /// Borrow dense item features, e.g. [`crate::Predictor::embed_batch`].
    /// Stores one float64 length per item; no pair table by default.
    pub fn dense(items: &'a DenseMatrix) -> Result<Self> {
        Self::build(Vectors::Dense(items), items.shape().0)
    }

    /// Borrow sparse item features, e.g. [`crate::features::Tfidf`] or
    /// transposed purchase histories. No dense feature buffer is needed.
    pub fn sparse(items: &'a CsrMatrix) -> Result<Self> {
        Self::build(Vectors::Sparse(items), items.shape().0)
    }

    fn build(vectors: Vectors<'a>, rows: usize) -> Result<Self> {
        ensure!(u32::try_from(rows).is_ok(), "too many item vectors");
        let mut norms = Vec::new();
        norms.try_reserve_exact(rows)?;
        for i in 0..rows {
            let squares = match vectors {
                Vectors::Dense(v) => v.row(i)?.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>(),
                Vectors::Sparse(v) => v.row(i)?.iter().map(|&(_, x)| f64::from(x).powi(2)).sum(),
            };
            norms.push(squares.sqrt());
        }
        Ok(Self {
            vectors,
            norms,
            cache: None,
            pool: None,
        })
    }

    /// Use an isolated pool of 1–256 threads for [`Self::rerank_lists`].
    /// Only queries are split. One thread (default) runs on the caller.
    pub fn with_threads(mut self, threads: usize) -> Result<Self> {
        self.pool = model::pool(threads)?;
        Ok(self)
    }

    /// For frequent requests on a small catalog, save one float64 cosine
    /// per unordered pair. `max_bytes` covers the lengths **and** the cache:
    /// `8 × n × (n + 1) / 2` bytes, checked before allocating pair storage.
    /// Direct and cached lookups have the same precision.
    pub fn with_pair_cache(mut self, max_bytes: usize) -> Result<Self> {
        let n = self.norms.len();
        let pairs = start(n);
        ensure!(
            pairs + n as u64 <= (max_bytes / size_of::<f64>()) as u64,
            "diversity index for {n} items exceeds {max_bytes} bytes"
        );
        if self.cache.is_none() {
            let mut cache = Vec::new();
            cache.try_reserve_exact(pairs as usize)?;
            for i in 1..n {
                for j in 0..i {
                    cache.push(self.similarity(i, j)?);
                }
            }
            self.cache = Some(cache);
        }
        Ok(self)
    }

    /// Logical bytes in the norms and optional pair cache. Excludes the
    /// borrowed item matrix, workers, query scratch and returned IDs.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(self.norms.as_slice()) + size_of_val(self.cache.as_deref().unwrap_or_default())
    }

    /// Positive part of the cosine, in `[0, 1]`. Returns `None` if either
    /// item has no signal. Negative cosines count as zero overlap.
    pub fn positive_cosine(&self, a: u32, b: u32) -> Result<Option<f64>> {
        let (a, b) = (a as usize, b as usize);
        ensure!(a.max(b) < self.norms.len(), "unknown item ID");
        if self.norms[a] == 0. || self.norms[b] == 0. {
            return Ok(None);
        }
        Ok(Some(if a == b { 1. } else { self.similarity(a, b)? }))
    }

    // Callers have checked the IDs are distinct and in bounds. Missing
    // features give no evidence of redundancy, so never incur a penalty.
    fn similarity(&self, a: usize, b: usize) -> Result<f64> {
        if let Some(cache) = &self.cache {
            return Ok(cache[start(a.max(b)) as usize + a.min(b)]);
        }
        let (u, v) = (self.norms[a], self.norms[b]);
        if u == 0. || v == 0. {
            return Ok(0.);
        }
        Ok(match self.vectors {
            Vectors::Dense(x) => super::cosine(x.row(a)?, u, x.row(b)?, v).max(0.),
            Vectors::Sparse(x) => (dot(x.row(a)?, x.row(b)?) / (u * v)).clamp(0., 1.),
        })
    }

    /// Number of unique, best-first IDs sufficient to fill `k` slots
    /// exactly as if the whole ranking were supplied. Use this as the top-k
    /// for the preceding stage. A single slot always takes the first ID.
    ///
    /// Before filling the last slot, some item in the first `k` remains.
    /// Its worst zero-based cost is `k - 1 + penalty`. An item starting at
    /// that rank or later cannot beat it, even with zero overlap: ties
    /// favor the earlier item. See `proofs/Diversify.lean`.
    pub fn prefix_len(k: usize, penalty: usize) -> Result<usize> {
        ensure!((1..=65_536).contains(&k), "top-k must be 1..65536");
        ensure!(penalty <= 65_536, "penalty must be 0..65536");
        Ok(if k == 1 {
            1
        } else {
            k + penalty.saturating_sub(1)
        })
    }

    /// Keep up to `k` items, choosing the unused item minimizing
    /// `original rank + penalty × largest positive cosine to an earlier pick`.
    /// Ties preserve input order. The first item stays first. Zero vectors
    /// have no penalty. `penalty` is in rank positions, not model-score units:
    /// 0 and 1 both preserve the input order.
    ///
    /// Only the first [`Self::prefix_len`] IDs are read and validated.
    /// They must be unique and in bounds. Empty lists stay empty.
    pub fn rerank(&self, ids: &[u32], k: usize, penalty: usize) -> Result<Vec<u32>> {
        let limit = Self::prefix_len(k, penalty)?;
        Scratch::default().rank(self, ids, k, penalty, limit)
    }

    /// Apply [`Self::rerank`] to a batch in query order, reusing scratch.
    /// Work per list is at most `k × prefix_len` pair comparisons. Each
    /// worker needs only linear scratch in the consumed prefix length.
    pub fn rerank_lists(
        &self,
        lists: &[impl AsRef<[u32]> + Sync],
        k: usize,
        penalty: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let limit = Self::prefix_len(k, penalty)?;
        if let Some(pool) = &self.pool {
            return pool.install(|| {
                lists
                    .par_iter()
                    .map_init(Scratch::default, |scratch, row| {
                        scratch.rank(self, row.as_ref(), k, penalty, limit)
                    })
                    .collect()
            });
        }
        let mut scratch = Scratch::default();
        lists
            .iter()
            .map(|row| scratch.rank(self, row.as_ref(), k, penalty, limit))
            .collect()
    }

    /// Measure overlap for the first `k` items of each list, **including**
    /// queries without purchases. Validates just those unique IDs. This
    /// requires no relevance labels. For quality and coverage on the same
    /// lists see [`super::report_recommendations`].
    pub fn report_overlap(
        &self,
        lists: impl IntoIterator<Item = impl AsRef<[u32]>>,
        k: usize,
    ) -> Result<Overlap> {
        ensure!((1..=65_536).contains(&k), "top-k must be 1..65536");
        let mut scratch = Scratch::default();
        let mut report = Overlap::default();
        let mut sum = 0.;
        for row in lists {
            let ids = scratch.prefix(row.as_ref(), k, self.norms.len())?;
            report.lists += 1;
            report.pairs = report
                .pairs
                .checked_add(start(ids.len()))
                .context("too many item pairs")?;
            for (i, &a) in ids.iter().enumerate() {
                for &b in &ids[..i] {
                    if let Some(x) = self.positive_cosine(a, b)? {
                        sum += x;
                    } else {
                        report.missing_pairs += 1;
                    }
                }
            }
        }
        let measured = report.pairs - report.missing_pairs;
        report.mean_positive_cosine = (measured > 0).then(|| sum / measured as f64);
        Ok(report)
    }
}

#[derive(Default)]
struct Scratch {
    sorted: Vec<u32>,
    candidates: Vec<Candidate>,
}

struct Candidate {
    cost: f64,
    checked: usize,
}

impl Scratch {
    fn prefix<'a>(&mut self, ids: &'a [u32], limit: usize, items: usize) -> Result<&'a [u32]> {
        let ids = &ids[..ids.len().min(limit)];
        self.sorted.clear();
        self.sorted.extend_from_slice(ids);
        self.sorted.sort_unstable();
        ensure!(
            self.sorted.last().is_none_or(|&id| (id as usize) < items),
            "unknown item ID"
        );
        ensure!(
            !self.sorted.windows(2).any(|pair| pair[0] == pair[1]),
            "duplicate item ID"
        );
        Ok(ids)
    }

    fn rank(
        &mut self,
        d: &Diversifier<'_>,
        ids: &[u32],
        k: usize,
        penalty: usize,
        limit: usize,
    ) -> Result<Vec<u32>> {
        let ids = self.prefix(ids, limit, d.norms.len())?;
        let count = k.min(ids.len());
        if penalty <= 1 || count <= 1 {
            return Ok(ids[..count].to_vec());
        }
        let mut picks = Vec::with_capacity(count);
        self.candidates.clear();
        self.candidates.extend((0..ids.len()).map(|i| Candidate {
            cost: i as f64,
            checked: 0,
        }));
        let mut first = 0;
        while picks.len() < count {
            let mut best = f64::INFINITY;
            let mut winner = first;
            for (i, c) in self.candidates.iter_mut().enumerate().skip(first) {
                if i as f64 >= best {
                    break;
                }
                // The maximum can only increase. Defer new comparisons
                // until this candidate might win, resuming where it stopped.
                while c.cost < best && c.checked < picks.len() {
                    let x = d.similarity(ids[i] as usize, picks[c.checked] as usize)?;
                    c.cost = c.cost.max(i as f64 + penalty as f64 * x);
                    c.checked += 1;
                }
                if c.cost < best {
                    best = c.cost;
                    winner = i;
                }
            }
            picks.push(ids[winner]);
            self.candidates[winner].cost = f64::INFINITY;
            while first < ids.len() && self.candidates[first].cost.is_infinite() {
                first += 1;
            }
        }
        Ok(picks)
    }
}

#[cfg(test)]
mod tests;
