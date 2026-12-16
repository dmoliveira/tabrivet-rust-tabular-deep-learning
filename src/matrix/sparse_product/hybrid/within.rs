//! Availability limits the two output lists. Neither the query weights
//! nor the graph nor the set of items contributing to the profile changes.
use super::{CandidateTable, Cell, CsrMatrix, HybridIndex, HybridQuery, HybridSession, Output};
use anyhow::Result;

impl HybridIndex {
    /// Rank only `eligible` items in **each source** before reciprocal rank
    /// fusion. Applies the same sorted, unique, in-range catalog IDs to all
    /// queries. An empty ID slice means no items are available. For a
    /// different list on each call, use [`HybridSession::search_within`].
    ///
    /// The original history and any overrides still contribute in full.
    /// [`Self::exclude_seen`] also hides previously seen items before
    /// each source selects its `k` winners. Removing an item can change
    /// **both** the order and the scores of the remaining recommendations.
    ///
    /// The output has the original catalog width. `max_bytes` covers its
    /// CSR offsets and pairs, as in [`Self::search_with`]. The workers share
    /// one membership table, at most 256 KiB, and each reuses a score row
    /// sized to the eligible list instead of a product lookup for all items.
    ///
    /// ```
    /// use tabrivet::matrix::{CsrMatrix, HybridIndex, HybridQuery};
    /// // Items 0, 1, 2 share a word. Buyers link 0 to 1 and 3.
    /// let items = CsrMatrix::from_sorted_rows(2, [[(0, 1.)], [(0, 1.)], [(0, 1.)], [(1, 1.)]])?;
    /// let graph = CsrMatrix::from_triplets(4, 4, [(0, 1, 2.), (0, 3, 1.)])?;
    /// let index = HybridIndex::new(items, graph, 4096)?.exclude_seen();
    /// let history = CsrMatrix::from_sorted_rows(4, [[(0, 1.)]])?;
    /// let query = HybridQuery::new(&history);
    /// // Product 1 wins both lists, but is out of stock.
    /// assert_eq!(index.search_with(query, 1, 1024)?.row(0)?[0].0, 1);
    /// let stock = [0, 2, 3];
    /// let found = index.search_within(query, &stock, 2, 1024)?;
    /// // Item 0 was seen. Items 2 and 3 now each get a first-place vote.
    /// assert_eq!(found.row(0)?, [(2, 1. / 61.), (3, 1. / 61.)]);
    /// let mut session = index.session();
    /// assert_eq!(session.search_within(query.row(0)?, &[3], 2)?, [(3, 1. / 61.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_within(
        &self,
        queries: HybridQuery<&CsrMatrix>,
        eligible: &[u32],
        k: usize,
        max_bytes: usize,
    ) -> Result<CsrMatrix> {
        self.validate(queries, k)?;
        let mut table = CandidateTable::default();
        let candidates = table.prepare(eligible, self.graph.width)?;
        let mut output = Output::new(queries.history.shape(), Some(k), max_bytes)?;
        self.visit(queries, Some(candidates), k, false, |_, row| {
            output.push(row)
        })?;
        Ok(output.matrix)
    }

    /// Like [`Self::search_within`], streaming best-first lists in query
    /// order, including empty results. Validates the shared candidate list
    /// and all input shapes before calling `emit`. As with
    /// [`Self::search_each_with`], a callback error stops the stream.
    pub fn search_each_within(
        &self,
        queries: HybridQuery<&CsrMatrix>,
        eligible: &[u32],
        k: usize,
        emit: impl FnMut(usize, &[(u32, f32)]) -> Result<()>,
    ) -> Result<()> {
        self.validate(queries, k)?;
        let mut table = CandidateTable::default();
        let candidates = table.prepare(eligible, self.graph.width)?;
        self.visit(queries, Some(candidates), k, true, emit)
    }
}

impl HybridSession<'_> {
    /// Like [`Self::search_with`], restricting both sources to the given
    /// original item IDs before selection, ranking and voting. Provide
    /// strictly increasing in-range IDs, or `&[]` for no items. See
    /// [`HybridIndex::search_within`] for an example.
    ///
    /// The ID list can change on every call. The content profile uses all
    /// its inputs. Only eligible output scores are computed and checked
    /// for overflow, including any later hidden by `exclude_seen`. The
    /// result borrows this session until its next use.
    pub fn search_within(
        &mut self,
        query: HybridQuery<&[(u32, f32)]>,
        eligible: &[u32],
        k: usize,
    ) -> Result<&[(u32, f32)]> {
        self.request(query, Some(eligible), k)
    }

    /// Retained capacity in bytes for the profile, two shortlists, votes,
    /// working rows and lookup tables. Includes earlier requests. Excludes
    /// the shared index, borrowed inputs, stack and allocator overhead.
    /// Sparse maps count only usable key/value capacity.
    pub fn buffer_bytes(&self) -> usize {
        let s = &self.scratch;
        self.table.buffer_bytes()
            + s.features.buffer_bytes()
            + s.products.as_ref().map_or(0, |p| p.buffer_bytes())
            + (s.profile.capacity()
                + s.votes.capacity()
                + s.scores.iter().map(Vec::capacity).sum::<usize>())
                * size_of::<Cell>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn availability_can_reverse_the_fused_order_and_refill_both_sources() -> Result<()> {
        // Text ranks 0, 1, 2. The graph ranks 2, 0, 1. With k=2,
        // removing 0 after voting keeps only 2. Removing it first makes
        // 1 and 2 tie, so the earlier product now wins.
        let text = CsrMatrix::from_sorted_rows(1, [[(0, 3.)], [(0, 2.)], [(0, 1.)]])?;
        let graph = CsrMatrix::from_triplets(3, 3, [(0, 2, 3.), (0, 0, 2.), (0, 1, 1.)])?;
        let index = HybridIndex::new(text, graph, 4096)?;
        let mut session = index.session();
        let query = HybridQuery::new(&[(0, 1.)][..]);
        let tie = 1. / 61. + 1. / 62.;
        assert_eq!(
            session.search_within(query, &[1, 2], 2)?,
            [(1, tie), (2, tie)]
        );
        assert!(session.scratch.products.is_none());
        let compact = session.buffer_bytes();
        assert_eq!(session.search_with(query, 2)?, [(0, tie), (2, 1. / 61.)]);
        assert!(session.buffer_bytes() > compact);
        assert!(session.search_within(query, &[], 2)?.is_empty());
        assert_eq!(session.search_within(query, &[2], 1)?, [(2, 2. / 61.)]);
        Ok(())
    }

    #[test]
    fn shared_availability_checks_masks_before_streaming_and_keeps_order() -> Result<()> {
        let items = CsrMatrix::from_sorted_rows(1, [[(0, 1.)]; 160])?;
        let graph = CsrMatrix::from_triplets(160, 160, [(0, 64, 3.), (0, 96, 1.)])?;
        let index = HybridIndex::new(items, graph, 8192)?
            .with_threads(3)?
            .exclude_seen();
        let history =
            CsrMatrix::from_sorted_rows(160, (0..401).map(|i| vec![((i % 2 + 2) * 32, -1.)]))?;
        let inputs = CsrMatrix::from_sorted_rows(160, [[(0, 1.)]; 401])?;
        let request = HybridQuery::new(&history)
            .with_content(&inputs)
            .with_behavior(&inputs);
        let ids = (64..144).collect::<Vec<_>>();
        let mut session = index.session();
        for invalid in [&[65, 64][..], &[64, 64], &[160]] {
            assert!(
                index
                    .search_each_within(request, invalid, 1, |_, _| panic!("invalid stream"))
                    .is_err()
            );
            assert!(session.search_within(request.row(0)?, invalid, 1).is_err());
        }
        let batch = index.search_within(request, &ids, 1, 8192)?;
        let mut next = 0;
        index.search_each_within(request, &ids, 1, |i, hits| {
            assert_eq!(i, next);
            assert_eq!(hits, batch.row(i)?);
            assert_eq!(hits, session.search_within(request.row(i)?, &ids, 1)?);
            if i % 2 == 0 {
                assert_eq!(hits, [(65, 1. / 61.)]);
            } else {
                assert_eq!(hits, [(64, 2. / 61.)]);
            }
            next += 1;
            Ok(())
        })?;
        assert_eq!(next, 401);
        let mut visits = 0;
        assert!(
            index
                .search_each_within(request, &[], 1, |i, hits| {
                    assert!(hits.is_empty());
                    visits += 1;
                    anyhow::ensure!(i < 7, "stop");
                    Ok(())
                })
                .is_err()
        );
        assert_eq!(visits, 8);
        Ok(())
    }

    #[test]
    fn only_eligible_outputs_can_overflow_and_failures_do_not_leak() -> Result<()> {
        let items = CsrMatrix::from_sorted_rows(1, [[(0, 1.)]; 3])?;
        let graph = CsrMatrix::from_triplets(3, 3, [(0, 0, f32::MAX), (0, 1, 1.)])?;
        let index = HybridIndex::new(items, graph, 1024)?
            .exclude_seen()
            .with_fusion([0., 1.], 0)?;
        let mut s = index.session();
        let q = HybridQuery::new(&[(0, 2.)][..]);
        assert_eq!(s.search_within(q, &[1, 2], 1)?, [(1, 1.)]);
        assert!(s.search_within(q, &[0, 1], 1).is_err());
        assert!(s.search_with(q, 1).is_err());
        assert!(
            s.search_within(q.with_content(&[(1, f32::NAN)]), &[], 1)
                .is_err()
        );
        assert!(s.search_within(q, &[1], 0).is_err());
        assert_eq!(s.search_within(q, &[1], 1)?, [(1, 1.)]);
        Ok(())
    }
}
