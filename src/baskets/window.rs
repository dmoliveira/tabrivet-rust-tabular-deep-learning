//! Owned, ID-aligned sparse counts and outcomes without a product catalog.
use super::{CsrBuilder, CsrMatrix, Items, PurchaseHistory, Visits, selected::count_days};
use anyhow::{Context, Result, ensure};
use std::ops::Range;

#[cfg(test)]
mod tests;

/// One row per shopper with history before a [`PurchaseHistory::window`].
/// Both matrices keep the entire catalog width, including unsold products.
#[derive(Debug, PartialEq)]
pub struct PurchaseWindow {
    /// Original shopper IDs in ascending order.
    pub shoppers: Vec<u64>,
    /// Distinct purchase days per product strictly before the window.
    /// Stored as `f32`, exact through 2²⁴ days.
    pub history: CsrMatrix,
    /// Binary purchases inside the window. Empty rows stay aligned.
    pub labels: CsrMatrix,
}

pub(super) fn push_labels(labels: &mut CsrBuilder, future: Visits<'_>, end: u32) -> Result<()> {
    let bought = Items::until(future, end);
    labels.push_row(bought.iter().map(|item| (item, 1.)))
}

const OFFSET: usize = size_of::<usize>();
const CELL: usize = size_of::<(u32, f32)>();

#[derive(Default)]
struct Layout {
    rows: usize,
    counts: usize,
    labels: usize,
}

impl Layout {
    fn matrix(&self, width: usize, cells: usize) -> Result<CsrBuilder> {
        // The joint budget check includes each offset and cell below.
        let bytes = (self.rows + 1) * OFFSET + cells * CELL;
        CsrBuilder::with_capacity(self.rows, width, cells, bytes)
    }
}

impl PurchaseHistory {
    /// Return ascending shopper IDs and their purchase-day counts before
    /// `cutoff`, as in [`super::Snapshot::into_history`]. Each row belongs
    /// to the ID at the same position. Omit shoppers with no prior purchases.
    /// Return an error if there are no earlier shoppers. Counts are stored
    /// as `f32` and may round above 2²⁴ distinct days.
    ///
    /// `max_bytes` covers **both** the IDs (eight bytes each) and logical
    /// CSR storage (eight bytes per nonzero and one `usize` per row plus
    /// a final offset). Count the cells before allocating the result. Scratch
    /// uses one `u32` per product and a fixed set of at most 4,096 bits.
    /// To select specific shoppers instead, use [`Self::history_for`].
    ///
    /// ```
    /// use tabrivet::baskets::PurchaseHistory;
    /// let sales = PurchaseHistory::new(4, [(1, 9, 2), (3, 7, 0), (2, 9, 2), (1, 5, 1)])?;
    /// let (ids, counts) = sales.counts_before(3, 1024)?;
    /// assert_eq!(ids, [5, 9]);
    /// assert_eq!(counts.row(1)?, [(2, 2.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn counts_before(&self, cutoff: u32, max_bytes: usize) -> Result<(Vec<u64>, CsrMatrix)> {
        let layout = self.layout(cutoff, None, max_bytes)?;
        self.collect_counts(cutoff, layout, |_| Ok(()))
    }

    /// Freeze counts before `days.start` and label purchases in `[start, end)`.
    /// A product bought on several later days counts once. A shopper who
    /// first appears in the window has no earlier row and is excluded.
    /// An empty or reversed interval or no earlier purchases is an error.
    ///
    /// `max_bytes` is **one** logical budget for the IDs and counts as in
    /// [`Self::counts_before`] plus the label CSR (including empty rows).
    /// The first pass checks sizes; the second fills the owned buffers.
    /// For ages, popularity or reranking, see [`super::PurchaseLog::window`].
    ///
    /// ```
    /// use tabrivet::{baskets::PurchaseHistory, ranking::report_discovery};
    /// let sales = PurchaseHistory::new(3, [
    ///     (1, 2, 0), (2, 8, 0), (2, 8, 1), (3, 2, 1), (3, 9, 2),
    /// ])?;
    /// let w = sales.window(3..5, 1024)?;
    /// assert_eq!(w.shoppers, [2, 8]);
    /// assert!(w.labels.row(1)?.is_empty());
    /// let graph = w.history.presence_neighbors(2, 1, 1024)?;
    /// let pool = w.history.mul_sparse_top_k(&graph, 2, 1024)?;
    /// let report = report_discovery(&w.history, &w.labels, pool.ranked_columns(), &[1])?;
    /// assert_eq!(report.at_k[0].new_hits, 1);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn window(&self, days: Range<u32>, max_bytes: usize) -> Result<PurchaseWindow> {
        ensure!(!days.is_empty(), "expected a nonempty purchase window");
        let layout = self.layout(days.start, Some(days.end), max_bytes)?;
        let mut labels = layout.matrix(self.item_count(), layout.labels)?;
        let (shoppers, history) = self.collect_counts(days.start, layout, |future| {
            push_labels(&mut labels, future, days.end)
        })?;
        Ok(PurchaseWindow {
            shoppers,
            history,
            labels: labels.finish()?,
        })
    }

    // Reserve exactly once per output vector. Charge the initial offsets
    // first, then one bounded row at a time, including every empty label row.
    fn layout(&self, cutoff: u32, end: Option<u32>, max_bytes: usize) -> Result<Layout> {
        const LIMIT: &str = "purchase rows exceed output byte budget";
        let offsets = (1 + usize::from(end.is_some())) * OFFSET;
        let mut remaining = max_bytes.checked_sub(offsets).context(LIMIT)?;
        let mut layout = Layout::default();
        for (_, past, future) in self.split(cutoff) {
            let counts = Items::until(past, cutoff).len();
            let labels = end.map_or(0, |end| Items::until(future, end).len());
            let bytes = size_of::<u64>() + offsets + (counts + labels) * CELL;
            remaining = remaining.checked_sub(bytes).context(LIMIT)?;
            layout.rows += 1;
            layout.counts += counts;
            layout.labels += labels;
        }
        ensure!(layout.rows > 0, "no purchases before day {cutoff}");
        Ok(layout)
    }

    fn collect_counts(
        &self,
        cutoff: u32,
        layout: Layout,
        mut visit: impl FnMut(Visits<'_>) -> Result<()>,
    ) -> Result<(Vec<u64>, CsrMatrix)> {
        let mut history = layout.matrix(self.item_count(), layout.counts)?;
        let mut shoppers = Vec::new();
        shoppers.try_reserve_exact(layout.rows)?;
        let mut counts = vec![0; self.item_count()];
        for (id, past, future) in self.split(cutoff) {
            shoppers.push(id);
            history.push_row(count_days(Some(past), &mut counts, &mut Items::new()))?;
            visit(future)?;
        }
        Ok((shoppers, history.finish()?))
    }
}
