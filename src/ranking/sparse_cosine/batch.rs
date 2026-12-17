//! A shared candidate list and one reusable workspace for a CSR query matrix.
use super::{CsrMatrix, Hit, SparseCosineSession, validate_ids};
use crate::ranking::batch::reserve_lists;
use anyhow::{Result, ensure};

impl SparseCosineSession<'_> {
    /// Stream one shortlist per nonempty CSR query row, using the `k`
    /// chosen at session creation. Checks the width and every row before
    /// delivering any results. The callback runs on this thread in row
    /// order. An error stops delivery and the session is reusable.
    pub fn search_each(
        &mut self,
        queries: &CsrMatrix,
        emit: impl FnMut(usize, &[Hit]) -> Result<()>,
    ) -> Result<()> {
        self.check_queries(queries)?;
        self.visit(queries, 0..self.norms.len(), emit)
    }

    /// Stream results for one shared set of **catalog IDs**. Validates
    /// this sorted, unique slice once. Empty eligibility still delivers
    /// one empty list per valid query. For a different set per query,
    /// use [`Self::search_within`].
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let items = CsrMatrix::from_sorted_rows(2, [[(0, 1.)], [(1, 1.)], [(0, -1.)]])?;
    /// let queries = CsrMatrix::from_sorted_rows(2, [[(1, 1.)], [(0, -1.)]])?;
    /// let index = SparseCosineIndex::new(items)?;
    /// let mut search = index.session(1, 1024)?;
    /// let mut winners = Vec::new();
    /// search.search_each_within(&queries, &[1, 2], |row, hits| {
    ///     winners.push((row, hits[0].0));
    ///     Ok(())
    /// })?;
    /// assert_eq!(winners, [(0, 1), (1, 2)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_each_within(
        &mut self,
        queries: &CsrMatrix,
        eligible: &[usize],
        emit: impl FnMut(usize, &[Hit]) -> Result<()>,
    ) -> Result<()> {
        validate_ids(eligible, self.norms.len())?;
        self.check_queries(queries)?;
        self.visit(queries, eligible.iter().copied(), emit)
    }

    /// Collect [`Self::search_each`] in row order. `max_bytes` limits
    /// logical output bytes, in addition to the session's own buffers.
    /// Budget a `Vec` header and `min(k, catalog_rows)` hits per row,
    /// even if [`Self::set_positive_only`] yields shorter lists.
    pub fn search_batch(&mut self, queries: &CsrMatrix, max_bytes: usize) -> Result<Vec<Vec<Hit>>> {
        self.collect_hits(queries, 0..self.norms.len(), max_bytes)
    }

    /// Collect [`Self::search_each_within`] in row order. Allow one
    /// `Vec` header plus `min(k, eligible.len())` `(usize, f64)` pairs
    /// per query even in positive-only mode. The output budget excludes
    /// the session's own buffers.
    pub fn search_batch_within(
        &mut self,
        queries: &CsrMatrix,
        eligible: &[usize],
        max_bytes: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        validate_ids(eligible, self.norms.len())?;
        self.collect_hits(queries, eligible.iter().copied(), max_bytes)
    }

    fn collect_hits(
        &mut self,
        queries: &CsrMatrix,
        ids: impl ExactSizeIterator<Item = usize> + Clone,
        max_bytes: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        self.check_queries(queries)?;
        let mut output = reserve_lists(queries.shape().0, self.top.k.min(ids.len()), max_bytes)?;
        self.visit(queries, ids, |_, hits| {
            output.push(hits.to_vec());
            Ok(())
        })?;
        Ok(output)
    }

    fn check_queries(&self, queries: &CsrMatrix) -> Result<()> {
        ensure!(
            queries.shape().1 == self.width(),
            "embedding width mismatch"
        );
        // CSR guarantees finite nonzero weights and sorted column IDs.
        // Offsets alone suffice to reject even a late zero-length query.
        ensure!(queries.row_lengths().all(|n| n != 0), "empty cosine query");
        Ok(())
    }

    fn visit(
        &mut self,
        queries: &CsrMatrix,
        ids: impl ExactSizeIterator<Item = usize> + Clone,
        mut emit: impl FnMut(usize, &[Hit]) -> Result<()>,
    ) -> Result<()> {
        let (offsets, cells) = queries.csr_parts();
        for (i, span) in offsets.windows(2).enumerate() {
            let row = &cells[span[0]..span[1]];
            emit(i, self.select_validated(row, ids.clone())?)?;
        }
        Ok(())
    }
}
