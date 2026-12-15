//! A request borrows its history and any source-specific overrides.
use super::{Cell, CsrMatrix};
use anyhow::{Result, ensure};

/// Choose different item signals for content and behavioral retrieval.
/// Both default to the history supplied to [`Self::new`]. Overrides replace
/// a source's input, not its [rank weight](super::HybridIndex::with_fusion).
/// Only the original history supplies the [seen mask](super::HybridIndex::exclude_seen).
///
/// Use `&CsrMatrix` for a batch or `&[(u32, f32)]` for one request.
/// A batch must have the same shopper and item order in each matrix.
/// The nonzero locations can differ. The view copies no matrix or row.
///
/// ```
/// use tabrivet::matrix::{CsrMatrix, HybridIndex, HybridQuery};
/// // 0 and 1 are mugs, 2 and 3 are teas.
/// let items = CsrMatrix::from_sorted_rows(2, [[(0, 1.)], [(0, 1.)], [(1, 1.)], [(1, 1.)]])?;
/// let graph = CsrMatrix::from_triplets(4, 4, [(0, 1, 1.)])?;
/// let index = HybridIndex::new(items, graph, 4096)?.exclude_seen();
/// let bought = CsrMatrix::from_sorted_rows(4, [[(0, 1.), (2, 1.)]])?;
/// let recent = CsrMatrix::from_sorted_rows(4, [[(2, 1.)]])?;
/// // Use only the recent tea for content, but all purchases for the graph.
/// let query = HybridQuery::new(&bought).with_content(&recent);
/// let hits = index.search_with(query, 2, 1024)?;
/// assert!(hits.ranked_columns().eq([vec![1, 3]]));
/// let mut session = index.session();
/// assert_eq!(session.search_with(query.row(0)?, 2)?, [(1, 1. / 61.), (3, 1. / 61.)]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct HybridQuery<T> {
    pub(super) history: T,
    content: Option<T>,
    behavior: Option<T>,
}

impl<T> HybridQuery<T> {
    /// Start with one history for both sources and for optional exclusion.
    pub fn new(history: T) -> Self {
        Self {
            history,
            content: None,
            behavior: None,
        }
    }

    /// Replace the weights used to build the item-feature profile.
    pub fn with_content(mut self, weights: T) -> Self {
        self.content = Some(weights);
        self
    }

    /// Replace the weights multiplied by the shared-buyer graph.
    pub fn with_behavior(mut self, weights: T) -> Self {
        self.behavior = Some(weights);
        self
    }
}

impl<'a> HybridQuery<&'a CsrMatrix> {
    /// Borrow one aligned request for [`super::HybridSession::search_with`].
    /// Reject mismatched matrix shapes before discarding the column counts.
    /// As with a hand-built slice, use the same item order as the index.
    pub fn row(&self, i: usize) -> Result<HybridQuery<&'a [(u32, f32)]>> {
        self.check_shapes()?;
        self.aligned_row(i)
    }

    pub(super) fn check_shapes(&self) -> Result<()> {
        for (source, input) in [("content", self.content), ("behavior", self.behavior)] {
            ensure!(
                input.is_none_or(|m| m.shape() == self.history.shape()),
                "{source} query shape must match history"
            );
        }
        Ok(())
    }

    // The batch path checks all shapes once before starting any workers.
    pub(super) fn aligned_row(&self, i: usize) -> Result<HybridQuery<&'a [Cell]>> {
        Ok(HybridQuery {
            history: self.history.row(i)?,
            content: self.content.map(|m| m.row(i)).transpose()?,
            behavior: self.behavior.map(|m| m.row(i)).transpose()?,
        })
    }
}

impl<'a> HybridQuery<&'a [Cell]> {
    pub(super) fn content(self) -> &'a [Cell] {
        self.content.unwrap_or(self.history)
    }

    pub(super) fn behavior(self) -> &'a [Cell] {
        self.behavior.unwrap_or(self.history)
    }

    pub(super) fn check_rows(self, width: usize) -> Result<()> {
        let validate = |row: &[Cell]| -> Result<()> {
            let mut previous = None;
            for &(item, weight) in row {
                ensure!(
                    (item as usize) < width && previous.is_none_or(|p| p < item),
                    "expected unique, sorted item IDs in bounds"
                );
                ensure!(
                    weight.is_finite() && weight != 0.,
                    "expected a finite nonzero item weight"
                );
                previous = Some(item);
            }
            Ok(())
        };
        validate(self.history)?;
        if let Some(row) = self.content {
            validate(row)?;
        }
        if let Some(row) = self.behavior
            && !std::ptr::eq(row, self.content())
        {
            validate(row)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
