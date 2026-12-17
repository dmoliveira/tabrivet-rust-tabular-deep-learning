//! Traverse original catalog rows for scalar queries and multi-query tiles.
use super::{
    Coordinates, CosineIndex, Entry, TopK, check_k, dot, model, norm, quantized, similarity,
};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::ops::Range;

#[cfg(test)]
mod tests;

/// Validated once per call. Shards partition *positions* in this view;
/// the IDs passed to the heap always refer to the original catalog.
pub(super) enum Candidates<'a> {
    Span(Range<usize>),
    Ids(&'a [usize]),
}

impl Candidates<'_> {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Span(range) => range.len(),
            Self::Ids(ids) => ids.len(),
        }
    }

    fn part(&self, positions: Range<usize>) -> Self {
        match self {
            Self::Span(r) => Self::Span(r.start + positions.start..r.start + positions.end),
            Self::Ids(ids) => Self::Ids(&ids[positions]),
        }
    }

    // Dispatch outside the hot loop. Contiguous queries retain a streaming
    // read of coordinates and lengths; gaps don't require a catalog mask.
    pub(super) fn walk<T>(
        &self,
        index: &CosineIndex,
        catalog: &[T],
        mut score: impl FnMut(usize, &[T], f64) -> Result<()>,
    ) -> Result<()> {
        let width = index.width;
        match self {
            Self::Span(r) => {
                let part = &catalog[r.start * width..r.end * width];
                let rows = part.chunks_exact(width).zip(&index.norms[r.clone()]);
                for (i, (item, &length)) in rows.enumerate() {
                    score(r.start + i, item, length)?;
                }
            }
            Self::Ids(ids) => {
                for &id in *ids {
                    let start = id * width;
                    score(id, &catalog[start..start + width], index.norms[id])?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn scan<T>(
        &self,
        index: &CosineIndex,
        catalog: &[T],
        query: &[T],
        scale: f64,
        top: &mut TopK<usize>,
        dot: impl Fn(&[T], &[T]) -> f64,
    ) -> Result<()> {
        self.walk(index, catalog, |id, row, length| {
            top.add(similarity(dot(query, row), scale, length), id)
        })
    }
}

pub(super) fn validate_ids(ids: &[usize], rows: usize) -> Result<()> {
    ensure!(
        ids.last().is_none_or(|&id| id < rows) && ids.is_sorted_by(|a, b| a < b),
        "expected unique, sorted eligible catalog IDs in bounds"
    );
    Ok(())
}

impl CosineIndex {
    pub(super) fn catalog(&self) -> Candidates<'_> {
        Candidates::Span(0..self.norms.len())
    }

    pub(super) fn candidates<'a>(&self, ids: &'a [usize]) -> Result<Candidates<'a>> {
        validate_ids(ids, self.norms.len())?;
        if let Some((&first, &last)) = ids.first().zip(ids.last())
            && last - first + 1 == ids.len()
        {
            return Ok(Candidates::Span(first..last + 1));
        }
        Ok(Candidates::Ids(ids))
    }

    pub(super) fn scan_other<T>(
        &self,
        catalog: &[T],
        id: usize,
        top: &mut TopK<usize>,
        dot: impl Fn(&[T], &[T]) -> f64,
    ) -> Result<()> {
        let query = &catalog[id * self.width..(id + 1) * self.width];
        for range in [0..id, id + 1..self.norms.len()] {
            Candidates::Span(range).scan(self, catalog, query, self.norms[id], top, &dot)?;
        }
        Ok(())
    }

    /// Return `(row index, cosine)` in descending similarity, with input order
    /// breaking ties regardless of scheduling or thread count.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(usize, f64)>> {
        self.search_in(query, &self.catalog(), k)
    }

    /// Score only `eligible` catalog rows **before** selecting the best `k`.
    /// Supply strictly increasing, in-range, zero-based row IDs. The result
    /// keeps the original IDs, with smaller IDs first for equal scores.
    /// Returns `min(k, eligible.len())` pairs, including zero or negative
    /// scores. Empty eligibility still requires a finite, nonzero query of
    /// the index width and `k` in 1–65,536.
    ///
    /// This borrows the IDs and reads the existing index. Both the exact
    /// and [quantized](Self::quantized) paths give the same scores as
    /// [`Self::search`] at that precision. Use [`Self::search_each_within`]
    /// when several queries share a list.
    ///
    /// ```
    /// use tabrivet::ranking::CosineIndex;
    /// let items = CosineIndex::new([[1., 0.], [0., 1.], [1., 0.], [-1., 0.]])?;
    /// // Both global winners (0 and 2) are unavailable.
    /// let hits = items.search_within(&[1., 0.], &[1, 3], 2)?;
    /// assert_eq!(hits, [(1, 0.), (3, -1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_within(
        &self,
        query: &[f32],
        eligible: &[usize],
        k: usize,
    ) -> Result<Vec<(usize, f64)>> {
        self.search_in(query, &self.candidates(eligible)?, k)
    }

    fn search_in(
        &self,
        query: &[f32],
        candidates: &Candidates<'_>,
        k: usize,
    ) -> Result<Vec<(usize, f64)>> {
        check_k(k)?;
        ensure!(query.len() == self.width, "embedding width mismatch");
        let k = k.min(candidates.len());
        if k == 0 {
            norm(query)?;
            return Ok(Vec::new());
        }
        match &self.vectors {
            Coordinates::F32(v) => self.search_one(v, query, norm(query)?, candidates, k, dot),
            Coordinates::Int8(v) => {
                let mut codes = Vec::new();
                let scale = quantized::append(query, &mut codes)?;
                self.search_one(v, &codes, scale, candidates, k, quantized::dot)
            }
        }
    }

    fn search_one<T: Sync>(
        &self,
        catalog: &[T],
        query: &[T],
        scale: f64,
        candidates: &Candidates<'_>,
        k: usize,
        dot: impl Fn(&[T], &[T]) -> f64 + Sync,
    ) -> Result<Vec<(usize, f64)>> {
        let rows = candidates.len();
        let scan = |part: &Candidates<'_>| -> Result<Vec<Entry<usize>>> {
            let mut top = TopK::new(k)?;
            part.scan(self, catalog, query, scale, &mut top, &dot)?;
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
                    .map(|i| scan(&candidates.part(model::shard(rows, workers, i))))
                    .collect::<Result<Vec<_>>>()
            })?;
            // Indexed iteration preserves shard order, including at the k-th tie.
            let mut merged = TopK::new(k)?;
            for item in parts.into_iter().flatten() {
                merged.add(item.score, item.value)?;
            }
            merged.take()
        } else {
            scan(candidates)?
        };
        Ok(best.into_iter().map(|e| (e.value, e.score)).collect())
    }
}
