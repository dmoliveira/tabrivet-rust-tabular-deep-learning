//! One source, without constructing a batch, mask matrix or fusion graph.
mod within;

use super::{
    Cell, CsrMatrix, Positions,
    source::{Source, rank_key},
    validate_k, validate_row,
};
use anyhow::{Result, ensure};

/// Search a borrowed feature × item matrix with one sparse row at a time.
/// Create with [`CsrMatrix::search_session`]. Each caller reuses its own
/// lookup tables and temporary rows. The index itself can be shared.
pub struct SparseSearch<'a> {
    index: &'a CsrMatrix,
    positions: Option<Positions>,
    blocks: Vec<within::Block>,
    work: Vec<Cell>,
    hits: Vec<Cell>,
}

impl CsrMatrix {
    /// Treat each row as a posting list of `(item ID, feature weight)`.
    /// For an item × feature matrix, [transpose](Self::transpose) it first.
    /// Uses the same positive scores as [`Self::mul_sparse_top_k`] with
    /// `self` on the **right**. Scratch uses at most 4 MiB of direct
    /// lookup slots, or a sparse map above 2²⁰ items, plus temporary rows
    /// that can grow to the number of matching items. These buffers grow
    /// on demand. [`SparseSearch::search_within`] instead uses storage
    /// proportional to the supplied candidate count.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let posts = CsrMatrix::from_sorted_rows(3, [
    ///     vec![(0, 1.), (1, 1.)], vec![(1, 1.), (2, 1.)],
    /// ])?;
    /// let mut search = posts.search_session();
    /// let query = [(0, 2.), (1, 2.)];
    /// assert_eq!(search.search(&query, 2)?, [(1, 4.), (0, 2.)]);
    /// assert_eq!(search.search_excluding(&query, &[1], 2)?, [(0, 2.), (2, 2.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_session(&self) -> SparseSearch<'_> {
        SparseSearch {
            index: self,
            positions: None,
            blocks: Vec::new(),
            work: Vec::new(),
            hits: Vec::new(),
        }
    }
}

impl SparseSearch<'_> {
    /// Retained buffer capacity in bytes: temporary pairs, candidate blocks
    /// and lookup slots. A sparse map counts usable key/value capacity.
    /// Excludes the index, input slices, stack, hash-table housekeeping
    /// and allocator overhead. Drop the session to release the buffers.
    pub fn buffer_bytes(&self) -> usize {
        let lookup = match &self.positions {
            None => 0,
            Some(Positions::Direct(ids)) => ids.capacity() * size_of::<u32>(),
            Some(Positions::Sparse(map)) => map.capacity() * size_of::<(u32, u32)>(),
        };
        lookup
            + self.blocks.capacity() * size_of::<within::Block>()
            + (self.work.capacity() + self.hits.capacity()) * size_of::<Cell>()
    }

    /// Supply strictly increasing in-range feature IDs and finite nonzero
    /// weights, as in [`CsrMatrix::row`]. Return up to `k` positive scores
    /// in descending order, smaller item IDs first on ties. `k` is 1–65,536.
    /// The slice borrows this session. Empty queries give empty lists.
    pub fn search(&mut self, query: &[(u32, f32)], k: usize) -> Result<&[(u32, f32)]> {
        self.search_excluding(query, &[], k)
    }

    /// Like [`Self::search`], excluding zero-based item IDs **before**
    /// selection so the next eligible matches can fill the list. IDs must
    /// be strictly increasing and in range. Even excluded scores must be
    /// finite. An invalid request leaves the session reusable.
    pub fn search_excluding(
        &mut self,
        query: &[(u32, f32)],
        excluded: &[u32],
        k: usize,
    ) -> Result<&[(u32, f32)]> {
        validate_k(k)?;
        validate_row(query, self.index.shape().0)?;
        self.validate_ids(excluded, "excluded")?;
        let mut source = Source {
            positions: self
                .positions
                .get_or_insert_with(|| Positions::new(self.index.width)),
            work: &mut self.work,
            excluded: excluded.iter().copied(),
            i: 0,
            k,
        };
        if let Err(e) = source.shortlist(query, self.index, &mut self.hits) {
            // A failed multiply may have left live offsets into a partial row.
            self.positions = None;
            return Err(e);
        }
        self.hits.sort_unstable_by_key(rank_key);
        Ok(&self.hits)
    }

    fn validate_ids(&self, ids: &[u32], kind: &str) -> Result<()> {
        ensure!(
            ids.last()
                .is_none_or(|&id| (id as usize) < self.index.width)
                && ids.windows(2).all(|w| w[0] < w[1]),
            "expected unique, sorted {kind} IDs in bounds"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflow_cannot_hide_behind_exclusions_or_poison_the_next_query() -> Result<()> {
        for width in [4, 513, (1 << 20) + 1] {
            let n = width.min(513);
            let posts = CsrMatrix::from_sorted_rows(
                width,
                [
                    (0..n)
                        .map(|id| (id, if id == 2 { f32::MAX } else { 1. }))
                        .collect::<Vec<_>>(),
                    vec![(0, -2.), (1, 1.), (3, 2.)],
                ],
            )?;
            let mut s = posts.search_session();
            assert!(s.search_excluding(&[(0, 2.)], &[2], 1).is_err());
            assert_eq!(
                s.search_excluding(&[(0, 1.), (1, 1.)], &[2], 2)?,
                [(3, 3.), (1, 2.)]
            );
            for bad in [&[1, 1][..], &[3, 2], &[width as u32]] {
                assert!(s.search_excluding(&[], bad, 1).is_err());
            }
            assert!(s.search(&[(1, 1.), (0, 1.)], 1).is_err());
            assert!(s.search(&[(2, 1.)], 1).is_err());
            assert!(s.search(&[(1, f32::NAN)], 1).is_err());
            assert!(s.search(&[], 0).is_err());
            assert!(s.search(&[], 1)?.is_empty());
            assert_eq!(s.search(&[(1, 1.)], 3)?, [(3, 2.), (1, 1.)]);
        }
        Ok(())
    }
}
