//! Request-ordered count rows without population statistics or labels.
use super::{CsrBuilder, CsrMatrix, Items, PurchaseHistory, PurchaseLog, Visits};
use anyhow::{Result, ensure};

// The log already collapsed duplicate (shopper, day, product) events.
// At most `cutoff` distinct days precede it. Drain just the touched
// counters in product order; each successful lookup consumes the iterator.
pub(super) fn count_days(
    past: Option<Visits<'_>>,
    counts: &mut [u32],
    seen: &mut Items,
) -> impl Iterator<Item = (usize, f32)> {
    if let Some(past) = past {
        for (_, item) in past {
            seen.insert(item as usize);
            counts[item as usize] += 1;
        }
    }
    seen.iter()
        .map(move |i| (i, std::mem::take(&mut counts[i]) as f32))
}

impl PurchaseLog {
    /// Count distinct purchase days strictly before `cutoff`. Keeps request
    /// order, duplicates and empty rows. `max_bytes` bounds the CSR output.
    /// See [`PurchaseHistory::history_for`] for budgets and examples.
    pub fn history_for(
        &self,
        cutoff: u32,
        shoppers: &[u64],
        max_bytes: usize,
    ) -> Result<CsrMatrix> {
        self.events.history_for(cutoff, shoppers, max_bytes)
    }

    /// Logical buffer budget for [`Self::history_session`], 12 bytes per product.
    pub fn history_session_bytes(&self) -> usize {
        self.events.history_session_bytes()
    }

    /// Reuse a single caller's count buffers across cutoffs and shoppers.
    /// See [`PurchaseHistory::history_session`] for an example.
    pub fn history_session(&self, max_bytes: usize) -> Result<HistorySession<'_>> {
        self.events.history_session(max_bytes)
    }
}

impl PurchaseHistory {
    /// Count distinct purchase days strictly before `cutoff` for a nonempty
    /// list of shopper IDs. Return one row per ID in the supplied order,
    /// preserving duplicates. Unknown shoppers and those with no earlier
    /// purchases get empty rows, even when the entire log is empty.
    ///
    /// This looks up each shopper in the log and visits only their earlier
    /// purchases. `max_bytes` covers the logical CSR output: eight bytes per
    /// stored pair and one `usize` per row plus a final offset. Scratch uses
    /// one `u32` per product and a fixed set of at most 4,096 product bits.
    /// For a stream of single-ID requests, reuse a [`Self::history_session`].
    /// For every earlier shopper in ID order, see [`Self::counts_before`].
    /// If you already have a [`super::Snapshot`], you can borrow rows from
    /// its [`history`](super::Snapshot::history).
    ///
    /// ```
    /// use tabrivet::baskets::PurchaseHistory;
    /// let log = PurchaseHistory::new(3, [(2, 7, 1), (4, 7, 1), (5, 8, 0)])?;
    /// let rows = log.history_for(5, &[8, 7, 99, 7], 1024)?;
    /// assert_eq!(rows.shape(), (4, 3));
    /// assert!(rows.row_lengths().eq([0, 1, 0, 1]));
    /// assert_eq!(rows.row(1)?, [(1, 2.)]);
    /// assert_eq!(rows.row(3)?, rows.row(1)?);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn history_for(
        &self,
        cutoff: u32,
        shoppers: &[u64],
        max_bytes: usize,
    ) -> Result<CsrMatrix> {
        ensure!(!shoppers.is_empty(), "expected at least one shopper ID");
        let width = self.item_count();
        let mut rows = CsrBuilder::with_capacity(shoppers.len(), width, 0, max_bytes)?;
        let mut counts = vec![0u32; width];
        for &id in shoppers {
            let past = self.past(id, cutoff);
            rows.push_row(count_days(past, &mut counts, &mut Items::new()))?;
        }
        rows.finish()
    }

    /// Logical buffer budget for [`Self::history_session`]: a counter
    /// and a potential `(product, days)` pair for each of 2–4,096 products.
    /// This excludes the shared log, stack and allocator overhead.
    pub fn history_session_bytes(&self) -> usize {
        self.item_count() * (size_of::<u32>() + size_of::<(u32, f32)>())
    }

    /// Allocate once to look up individual shoppers at arbitrary cutoffs.
    /// The result of each lookup borrows this caller's workspace. Use
    /// [`Self::history_for`] when you need to keep several rows together.
    ///
    /// ```
    /// use tabrivet::baskets::PurchaseHistory;
    /// let log = PurchaseHistory::new(3, [(2, 7, 1), (4, 7, 1), (5, 8, 0)])?;
    /// let mut reader = log.history_session(log.history_session_bytes())?;
    /// assert_eq!(reader.row(5, 7), [(1, 2.)]);
    /// assert!(reader.row(5, 8).is_empty()); // day 5 is still excluded
    /// assert_eq!(reader.row(4, 7), [(1, 1.)]); // move back in time
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn history_session(&self, max_bytes: usize) -> Result<HistorySession<'_>> {
        let bytes = self.history_session_bytes();
        ensure!(
            bytes <= max_bytes,
            "history session needs {bytes} bytes, budget is {max_bytes}"
        );
        let width = self.item_count();
        let mut entries = Vec::new();
        entries.try_reserve_exact(width)?;
        Ok(HistorySession {
            events: self,
            counts: vec![0; width],
            entries,
        })
    }
}

/// Per-caller count and result buffers from [`PurchaseHistory::history_session`]
/// or [`PurchaseLog::history_session`].
/// The log is shared. No previous answer is cached.
pub struct HistorySession<'a> {
    events: &'a PurchaseHistory,
    counts: Vec<u32>,
    entries: Vec<(u32, f32)>,
}

impl HistorySession<'_> {
    /// Retained heap capacity in bytes, including unused result slots.
    pub fn buffer_bytes(&self) -> usize {
        self.counts.capacity() * size_of::<u32>()
            + self.entries.capacity() * size_of::<(u32, f32)>()
    }

    /// Borrow one sorted CSR row of distinct purchase-day counts strictly
    /// before `cutoff`. Returns an empty slice for missing or future-only
    /// shoppers. Read the result before the next lookup. Cutoffs and IDs
    /// can arrive in any order, including repeats. To turn counts into a
    /// profile, pass the row to [`crate::matrix::ProductSession::normalized_row`].
    pub fn row(&mut self, cutoff: u32, shopper: u64) -> &[(u32, f32)] {
        let past = self.events.past(shopper, cutoff);
        self.entries.clear();
        for (i, days) in count_days(past, &mut self.counts, &mut Items::new()) {
            self.entries.push((i as u32, days));
        }
        &self.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::DenseMatrix;
    use proptest::prelude::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn empty_and_future_only_rows_still_need_offsets() -> Result<()> {
        let items = DenseMatrix::from_flat(1, vec![1.; 2])?;
        let empty = PurchaseLog::new(items.clone(), [])?;
        let future = PurchaseLog::new(items, [(0, 7, 1), (u32::MAX, 0, 0)])?;
        let ids = [u64::MAX, 7, 0];
        let bytes = 4 * size_of::<usize>();
        for (log, cutoff) in [(&empty, 10), (&future, 0)] {
            assert!(log.history_for(cutoff, &[], usize::MAX).is_err());
            assert!(log.history_for(cutoff, &ids, bytes - 1).is_err());
            let rows = log.history_for(cutoff, &ids, bytes)?;
            assert_eq!(rows.shape(), (3, 2));
            assert_eq!(rows.csr_parts().0, [0; 4]);
            let mut reader = log.history_session(24)?;
            for id in ids {
                assert!(reader.row(cutoff, id).is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn cutoff_and_catalog_edges_match_in_packed_and_wide_logs() -> Result<()> {
        let items = CsrMatrix::from_triplets(4096, 1, [])?;
        let id = u64::MAX;
        let last = (1 << 20) - 1;
        let events = [(last, id, 4095), (0, 0, 64), (0, id, 4095), (0, id, 4095)];
        let packed = PurchaseLog::from_sparse(items.clone(), events)?;
        let wide = PurchaseLog::from_sparse(
            items,
            events
                .into_iter()
                .chain([(u32::MAX, id, 63), (u32::MAX - 1, 0, 1)]),
        )?;
        let ids = [id, 0, 7, id];
        for cutoff in [1, last, last + 1] {
            let rows = packed.history_for(cutoff, &ids, 128)?;
            assert_eq!(rows, wide.history_for(cutoff, &ids, 128)?);
            assert_eq!(rows.row(0)?, [(4095, if cutoff > last { 2. } else { 1. })]);
            assert_eq!(rows.row(1)?, [(64, 1.)]);
            assert!(rows.row(2)?.is_empty());
            assert_eq!(rows.row(0)?, rows.row(3)?);
        }
        let rows = wide.history_for(u32::MAX, &ids, 128)?;
        assert_eq!(rows.row(0)?, [(4095, 2.)]);
        assert_eq!(rows.row(1)?, [(1, 1.), (64, 1.)]);
        assert_eq!(wide.purchases().purchased_items(last..u32::MAX)?, [1, 4095]);
        let wide = wide.into_purchases();
        assert_eq!(wide.history_for(u32::MAX, &ids, 128)?, rows);
        let mut reader = wide.history_session(49_152)?;
        for day in [u32::MAX, last, last + 1, 1, 0, u32::MAX] {
            let expected = wide.history_for(day, &ids, 128)?;
            for (i, id) in ids.into_iter().enumerate() {
                assert_eq!(reader.row(day, id), expected.row(i)?);
            }
        }
        Ok(())
    }

    #[test]
    fn one_session_can_alternate_between_full_empty_and_partial_rows() -> Result<()> {
        let products = CsrMatrix::from_triplets(4096, 1, [])?;
        let events = (0..4096)
            .rev()
            .map(|i| (3, 7, i))
            .chain([(2, 7, 63), (3, 7, 63)]);
        let log = PurchaseLog::from_sparse(products, events)?;
        let bytes = log.history_session_bytes();
        assert_eq!(bytes, 49_152);
        assert!(log.history_session(bytes - 1).is_err());
        let mut reader = log.history_session(bytes)?;
        for _ in 0..2 {
            let full = reader.row(4, 7);
            assert!(
                full.iter()
                    .copied()
                    .eq((0..4096).map(|i| (i, if i == 63 { 2. } else { 1. })))
            );
            assert!(reader.row(4, 8).is_empty());
            assert_eq!(reader.row(3, 7), [(63, 1.)]);
            assert!(reader.row(2, 7).is_empty());
            assert_eq!(reader.buffer_bytes(), bytes);
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn ordered_requests_match_day_sets_at_the_exact_budget(
            events in prop::collection::vec((0u32..10, 0u64..7, 0usize..9), 0..130),
            ids in prop::collection::vec(0u64..9, 1..28),
            cutoff in 0u32..11,
        ) {
            let mut days = BTreeMap::new();
            for &(day, id, product) in &events {
                if day < cutoff {
                    days.entry((id, product)).or_insert_with(BTreeSet::new).insert(day);
                }
            }
            let expected = CsrMatrix::from_sorted_rows(9, ids.iter().map(|&id| {
                days.range((id, 0)..=(id, 8)).map(|(&(_, i), dates)| (i, dates.len() as f32))
            })).unwrap();
            let bytes = expected.summary().sparse_bytes;
            let items = DenseMatrix::from_flat(1, vec![1.; 9]).unwrap();
            let log = PurchaseLog::new(items, events).unwrap();
            prop_assert!(log.history_for(cutoff, &ids, bytes - 1).is_err());
            let mut reader = log.history_session(9 * 12).unwrap();
            for (i, &id) in ids.iter().enumerate() {
                prop_assert_eq!(reader.row(cutoff, id), expected.row(i).unwrap());
            }
            prop_assert_eq!(log.history_for(cutoff, &ids, bytes).unwrap(), expected);
        }
    }
}
