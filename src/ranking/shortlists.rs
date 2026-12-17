//! A report borrows one prefix at a time. The full length is needed for
//! `metrics.rows()` even when only ten of a million scores are ranked.
use super::{
    DiscoveryAtK, DiscoveryReport, RankingAtK, RankingReport, RecommendationReport, discovery,
    exposure, report,
};
use crate::matrix::CsrMatrix;
use anyhow::{Result, ensure};
use std::collections::HashSet;

#[cfg(test)]
mod tests;

pub(super) trait Source {
    fn prefixes(
        self,
        items: usize,
        limits: impl ExactSizeIterator<Item = usize>,
        visit: impl FnMut(usize, &[u32], usize) -> Result<()>,
    ) -> Result<()>;
}

pub(super) struct Lists<I>(pub I);

impl<I: IntoIterator<Item: AsRef<[u32]>>> Source for Lists<I> {
    fn prefixes(
        self,
        items: usize,
        limits: impl ExactSizeIterator<Item = usize>,
        mut visit: impl FnMut(usize, &[u32], usize) -> Result<()>,
    ) -> Result<()> {
        let mut lists = self.0.into_iter();
        let mut seen = HashSet::new();
        for (row, limit) in limits.enumerate() {
            let Some(list) = lists.next() else {
                anyhow::bail!("missing shortlist for query {row}");
            };
            let ids = list.as_ref();
            // Validate even the unseen tail and lists for unlabeled queries.
            seen.clear();
            for &item in ids {
                ensure!(
                    (item as usize) < items,
                    "unknown item {item} at query {row}"
                );
                ensure!(seen.insert(item), "duplicate item {item} at query {row}");
            }
            visit(row, &ids[..limit.min(ids.len())], ids.len())?;
        }
        ensure!(lists.next().is_none(), "more shortlists than queries");
        Ok(())
    }
}

impl Source for &CsrMatrix {
    fn prefixes(
        self,
        items: usize,
        limits: impl ExactSizeIterator<Item = usize>,
        mut visit: impl FnMut(usize, &[u32], usize) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            self.shape() == (limits.len(), items),
            "scores must match relevance shape"
        );
        // CSR construction already checked bounds and uniqueness. Both
        // buffers grow only as needed, independently of the catalog width.
        let mut cells = Vec::new();
        let mut ids = Vec::new();
        for (row, limit) in limits.enumerate() {
            if limit == 0 {
                // Ranking without exposure only needs the offsets here.
                visit(row, &[], self.row_range(row)?.len())?;
                continue;
            }
            let total = self.ranked_prefix(row, limit, &mut cells)?;
            ids.clear();
            ids.extend(cells.iter().map(|e| e.0));
            visit(row, &ids, total)?;
        }
        Ok(())
    }
}

impl CsrMatrix {
    /// Evaluate sparse scores against all relevant items, including misses.
    /// Equivalent to passing [`Self::ranked_columns`] to
    /// [`crate::ranking::report_shortlists`] for matching shapes. Rows
    /// are queries and columns are items. Higher scores come first, ties
    /// prefer smaller IDs, negative scores participate and absent cells
    /// never do. An empty list for a labeled query scores zero.
    ///
    /// Store integer grades 1–31 in `relevance`, with at least one
    /// positive grade overall. Supply 1–64 distinct cutoffs in 1–65,536.
    /// For `m = max(10, largest cutoff)`, ranking reuses O(m) scratch:
    /// at most `2*m` score pairs, `m` IDs and `m` grades, plus spare
    /// capacity. The summary still counts every stored score and computes
    /// NDCG and MRR at ten. On unlabeled queries it reads only the score
    /// row offsets. For catalog coverage use [`Self::report_recommendations`].
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let scores = CsrMatrix::from_sorted_rows(4, [[(0, -1.), (2, 3.)]])?;
    /// let labels = CsrMatrix::from_sorted_rows(4, [[(0, 2.), (1, 1.)]])?;
    /// let r = scores.report_shortlists(&labels, &[1, 2])?;
    /// assert_eq!(r.at_k[0].hits, 0);
    /// assert_eq!(r.at_k[1].recall, 0.5); // item 0 found, item 1 missing
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn report_shortlists(&self, relevance: &Self, cutoffs: &[usize]) -> Result<RankingReport> {
        self.report_shortlists_by_query(relevance, cutoffs, |_, _| {})
    }

    /// Like [`Self::report_shortlists`], calling `visit(row, scores)` on
    /// labeled queries in row order, then increasing requested cutoff order.
    /// Earlier visits can precede an invalid grade in a later row.
    pub fn report_shortlists_by_query(
        &self,
        relevance: &Self,
        cutoffs: &[usize],
        visit: impl FnMut(usize, RankingAtK),
    ) -> Result<RankingReport> {
        report::by_query(relevance, self, cutoffs, visit)
    }

    /// Like [`Self::report_shortlists`], plus exposure on **all** rows,
    /// even those without labels. Tracks the best position of each distinct
    /// item shown through the largest requested cutoff, as in
    /// [`crate::ranking::report_recommendations`].
    pub fn report_recommendations(
        &self,
        relevance: &Self,
        cutoffs: &[usize],
    ) -> Result<RecommendationReport> {
        exposure::with_observer(relevance, self, cutoffs, |_, _, _| Ok(()))
    }

    /// Like [`Self::report_recommendations`], splitting matches into
    /// repeats and first-time hits as in [`crate::ranking::report_discovery`].
    /// All three matrices must have the same shape and item order. Every
    /// stored entry in the pre-prediction `history` counts as seen.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let past = CsrMatrix::from_sorted_rows(4, [[(1, 3.)]])?;
    /// let labels = CsrMatrix::from_sorted_rows(4, [[(1, 1.), (2, 1.), (3, 1.)]])?;
    /// let scores = CsrMatrix::from_sorted_rows(4, [[(1, 5.), (2, 2.)]])?;
    /// let r = scores.report_discovery(&past, &labels, &[2])?;
    /// assert_eq!((r.at_k[0].repeat_hits, r.at_k[0].new_hits), (1, 1));
    /// assert_eq!(r.new_positives, 2); // includes the missed item 3
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn report_discovery(
        &self,
        history: &Self,
        relevance: &Self,
        cutoffs: &[usize],
    ) -> Result<DiscoveryReport> {
        self.report_discovery_by_query(history, relevance, cutoffs, |_, _| {})
    }

    /// Like [`Self::report_discovery`], calling `visit(row, counts)` on
    /// every labeled row, including misses, then each requested cutoff in
    /// increasing order. Earlier visits can precede a later grade error.
    pub fn report_discovery_by_query(
        &self,
        history: &Self,
        relevance: &Self,
        cutoffs: &[usize],
        visit: impl FnMut(usize, DiscoveryAtK),
    ) -> Result<DiscoveryReport> {
        discovery::by_query(history, relevance, self, cutoffs, visit)
    }
}
