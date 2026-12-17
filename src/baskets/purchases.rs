//! Keep one chronological slice per shopper. A cutoff borrows the start
//! of each slice; a label window borrows the following span.
mod builder;

use anyhow::{Result, ensure};
pub use builder::PurchaseHistoryBuilder;
use std::{ops::Range, slice};

type Event = (u32, u64, usize);
type Purchase = (u32, u32); // day, item
type Shoppers = Vec<(u64, usize)>;
const ITEM_BITS: u32 = 12;
const ITEM_MASK: u32 = (1 << ITEM_BITS) - 1;
const PACKED_LAST_DAY: u32 = u32::MAX >> ITEM_BITS;

fn pack(day: u32, item: u32) -> u32 {
    (day << ITEM_BITS) | item
}

fn check_width(items: usize) -> Result<()> {
    ensure!(
        (2..=Items::LIMIT).contains(&items),
        "expected a shortlist of 2..4096 items"
    );
    Ok(())
}

// Compact one shopper at a time. The same item and day at the next
// shopper boundary is a different purchase. `kept` never overtakes `j`.
fn compact_row<T: Copy + Ord>(visits: &mut [T], row: Range<usize>, mut kept: usize) -> usize {
    visits[row.clone()].sort_unstable();
    let first = row.start;
    for j in row {
        if j == first || visits[j] != visits[kept - 1] {
            visits[kept] = visits[j];
            kept += 1;
        }
    }
    kept
}

/// An event-only index for purchase counts and evaluation windows. Stores the
/// number of products and the distinct `(day, shopper ID, product ID)`
/// events, without requiring descriptions, embeddings or a feature matrix.
/// Use [`Self::window`] for counts and labels in shopper order, or
/// [`super::PurchaseLog`] for catalog features and ranking snapshots.
/// Day counts are accumulated as integers, then stored as `f32`.
/// All counts through 2²⁴ are exact; larger counts may round.
///
/// ```
/// use tabrivet::baskets::PurchaseHistory;
/// let sales = PurchaseHistory::new(3, [(2, 7, 1), (2, 7, 1), (4, 7, 1), (5, 8, 0)])?;
/// let mut caller = sales.history_session(sales.history_session_bytes())?;
/// assert_eq!(caller.row(5, 7), [(1, 2.)]);
/// assert!(caller.row(5, 8).is_empty());
/// assert_eq!(sales.purchased_items(4..6)?, [0, 1]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct PurchaseHistory {
    items: usize,
    // Ascending shopper ID and exclusive end in `visits`. No empty rows.
    shoppers: Shoppers,
    visits: Storage,
}

// Both layouts sort by day, then item. Choose once for the whole log.
enum Storage {
    Packed(Vec<u32>),
    Wide(Vec<Purchase>),
}

/// Cloning a row copies just a cursor, never the underlying purchases.
#[derive(Clone)]
pub(super) enum Visits<'a> {
    Packed(slice::Iter<'a, u32>),
    Wide(slice::Iter<'a, Purchase>),
}

impl Iterator for Visits<'_> {
    type Item = Purchase;

    fn next(&mut self) -> Option<Purchase> {
        match self {
            Self::Packed(it) => it.next().map(|&v| (v >> ITEM_BITS, v & ITEM_MASK)),
            Self::Wide(it) => it.next().copied(),
        }
    }
}

impl DoubleEndedIterator for Visits<'_> {
    fn next_back(&mut self) -> Option<Purchase> {
        match self {
            Self::Packed(it) => it.next_back().map(|&v| (v >> ITEM_BITS, v & ITEM_MASK)),
            Self::Wide(it) => it.next_back().copied(),
        }
    }
}

impl PurchaseHistory {
    /// Index purchases for `2..=4096` products. Product IDs are zero-based
    /// and must be below `items`. Shopper IDs can be arbitrary `u64` values.
    /// Events may arrive in any order. Repeating a product on the same day
    /// for the same shopper counts once. Empty logs are allowed. This
    /// collects the input triples; for a stream use [`PurchaseHistoryBuilder`]
    /// or [`Self::from_csv`].
    pub fn new(items: usize, events: impl IntoIterator<Item = (u32, u64, usize)>) -> Result<Self> {
        check_width(items)?;
        let events: Vec<_> = events.into_iter().collect();
        let mut low = u64::MAX;
        let mut high = 0;
        let mut last = 0;
        for &(day, id, item) in &events {
            ensure!(item < items, "unknown item index");
            low = low.min(id);
            high = high.max(id);
            last = last.max(day);
        }
        let (shoppers, visits) = if last <= PACKED_LAST_DAY {
            let (rows, values) = Self::index(events, low, high, pack);
            (rows, Storage::Packed(values))
        } else {
            let (rows, values) = Self::index(events, low, high, |day, item| (day, item));
            (rows, Storage::Wide(values))
        };
        Ok(Self {
            items,
            shoppers,
            visits,
        })
    }

    /// Catalog width, including products with no purchases.
    pub fn item_count(&self) -> usize {
        self.items
    }

    /// Logical bytes for shopper IDs and end offsets, plus the deduplicated
    /// events. A day below 2²⁰ fits with the product ID in four bytes. If
    /// any day is at least 2²⁰, all events use eight bytes. Excludes spare capacity,
    /// allocator overhead and caller buffers.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(self.shoppers.as_slice())
            + match &self.visits {
                Storage::Packed(v) => size_of_val(v.as_slice()),
                Storage::Wide(v) => size_of_val(v.as_slice()),
            }
    }

    /// Distinct product IDs sold in `days`, sorted for candidate search.
    /// Include the start and exclude the end. An empty range returns no
    /// IDs. A reversed range is an error. Compute once per window and
    /// share the result across shoppers. For the last week before `day`,
    /// pass `day.saturating_sub(7)..day`.
    pub fn purchased_items(&self, days: Range<u32>) -> Result<Vec<usize>> {
        ensure!(days.start <= days.end, "reversed purchase window");
        let mut sold = Items::new();
        if !days.is_empty() {
            for (_, past, _) in self.split(days.end) {
                for (day, item) in past.rev() {
                    if day < days.start {
                        break;
                    }
                    sold.insert(item as usize);
                }
            }
        }
        let mut ids = Vec::with_capacity(sold.iter().count());
        ids.extend(sold.iter());
        Ok(ids)
    }

    fn index<T: Copy + Ord + Default>(
        mut events: Vec<Event>,
        low: u64,
        high: u64,
        encode: impl Fn(u32, u32) -> T,
    ) -> (Shoppers, Vec<T>) {
        // Count and scatter only when the offsets cost at most one usize
        // per event. Never size an allocation from an arbitrary shopper ID.
        if !events.is_empty() && high - low < events.len() as u64 {
            return Self::group(events, low, (high - low) as usize + 1, encode);
        }
        events.sort_unstable_by_key(|&(day, id, item)| (id, day, item));
        events.dedup();
        let mut shoppers = Vec::new();
        let mut end = 0;
        for row in events.chunk_by(|a, b| a.1 == b.1) {
            end += row.len();
            shoppers.push((row[0].1, end));
        }
        let visits = events
            .into_iter()
            .map(|(day, _, i)| encode(day, i as u32))
            .collect();
        (shoppers, visits)
    }

    fn group<T: Copy + Ord + Default>(
        events: Vec<Event>,
        low: u64,
        span: usize,
        encode: impl Fn(u32, u32) -> T,
    ) -> (Shoppers, Vec<T>) {
        let mut offsets = vec![0; span];
        for &(_, id, _) in &events {
            offsets[(id - low) as usize] += 1;
        }
        let mut start = 0;
        for count in &mut offsets {
            let length = *count;
            *count = start;
            start += length;
        }
        // Stable scatter preserves chronological input. The write cursors
        // become end offsets, including for shoppers absent from the log.
        let mut visits = vec![T::default(); events.len()];
        for (day, id, i) in events {
            let next = &mut offsets[(id - low) as usize];
            visits[*next] = encode(day, i as u32);
            *next += 1;
        }
        let mut shoppers = Vec::new();
        let mut start = 0;
        let mut kept = 0;
        for (i, end) in offsets.into_iter().enumerate() {
            if start == end {
                continue;
            }
            kept = compact_row(&mut visits, start..end, kept);
            shoppers.push((low + i as u64, kept));
            start = end;
        }
        visits.truncate(kept);
        (shoppers, visits)
    }

    /// Find one shopper without walking any other shopper's events.
    pub(super) fn past(&self, id: u64, cutoff: u32) -> Option<Visits<'_>> {
        let i = self.shoppers.binary_search_by_key(&id, |s| s.0).ok()?;
        let start = if i == 0 { 0 } else { self.shoppers[i - 1].1 };
        let (past, _) = self.visits.split(start..self.shoppers[i].1, cutoff)?;
        Some(past)
    }

    /// Same eligibility and row order for both sides of the cutoff.
    pub(super) fn split(&self, cutoff: u32) -> impl Iterator<Item = (u64, Visits<'_>, Visits<'_>)> {
        let mut start = 0;
        self.shoppers.iter().filter_map(move |&(id, end)| {
            let range = start..end;
            start = end;
            let (past, future) = self.visits.split(range, cutoff)?;
            Some((id, past, future))
        })
    }
}

impl Storage {
    fn split(&self, range: Range<usize>, cutoff: u32) -> Option<(Visits<'_>, Visits<'_>)> {
        match self {
            Self::Packed(v) => {
                let (a, b) = split_row(&v[range], cutoff, |&x| x >> ITEM_BITS)?;
                Some((Visits::Packed(a), Visits::Packed(b)))
            }
            Self::Wide(v) => {
                let (a, b) = split_row(&v[range], cutoff, |x| x.0)?;
                Some((Visits::Wide(a), Visits::Wide(b)))
            }
        }
    }
}

fn split_row<T>(
    row: &[T],
    cutoff: u32,
    day: impl Fn(&T) -> u32,
) -> Option<(slice::Iter<'_, T>, slice::Iter<'_, T>)> {
    if day(&row[0]) >= cutoff {
        return None;
    }
    let (past, future) = row.split_at(row.partition_point(|p| day(p) < cutoff));
    Some((past.iter(), future.iter()))
}

/// The 4,096-product catalog fits in 64 words and one mask of nonempty
/// words. Walk only set bits to emit sorted, unique CSR cells.
pub(super) struct Items {
    words: [u64; 64],
    active: u64,
}

impl Items {
    pub(super) const LIMIT: usize = 1 << ITEM_BITS;

    pub(super) fn new() -> Self {
        Self {
            words: [0; 64],
            active: 0,
        }
    }

    pub(super) fn insert(&mut self, item: usize) {
        let word = item / 64;
        self.active |= 1 << word;
        self.words[word] |= 1 << (item % 64);
    }

    pub(super) fn until(visits: Visits<'_>, end: u32) -> Self {
        let mut items = Self::new();
        for (day, item) in visits {
            if day >= end {
                break;
            }
            items.insert(item as usize);
        }
        items
    }

    fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let next = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(next)
        })
    }

    pub(super) fn len(&self) -> usize {
        Self::bits(self.active)
            .map(|i| self.words[i].count_ones() as usize)
            .sum()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        Self::bits(self.active).flat_map(|i| Self::bits(self.words[i]).map(move |j| 64 * i + j))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::BTreeSet;

    #[test]
    fn event_index_respects_catalog_and_encoding_boundaries() -> Result<()> {
        for width in [0, 1, 4097, usize::MAX] {
            assert!(PurchaseHistory::new(width, []).is_err());
        }
        assert!(PurchaseHistory::new(4096, [(0, 0, 4096)]).is_err());
        let empty = PurchaseHistory::new(2, [])?;
        assert_eq!(empty.storage_bytes(), 0);
        assert!(empty.purchased_items(0..u32::MAX)?.is_empty());
        let end = 2;
        assert!(empty.purchased_items(3..end).is_err());
        let last = (1 << 20) - 1;
        for (day, size) in [(last, 4), (last + 1, 8), (u32::MAX - 1, 8)] {
            let events = [
                (day, u64::MAX, 4095),
                (day, 0, 63),
                (day, 0, 63),
                (day - 1, 0, 64),
                (day, u64::MAX, 63),
            ];
            let log = PurchaseHistory::new(4096, events)?;
            assert_eq!(log.item_count(), 4096);
            assert_eq!(
                log.storage_bytes(),
                2 * size_of::<(u64, usize)>() + 4 * size
            );
            assert_eq!(log.purchased_items(day - 1..day)?, [64]);
            assert_eq!(log.purchased_items(day..day + 1)?, [63, 4095]);
            assert!(log.purchased_items(day..day)?.is_empty());
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn sold_ids_match_a_scan_across_cutoffs(
            events in prop::collection::vec((0u32..32, 0u64..19, 0usize..256), 0..180),
            start in 0u32..34,
            length in 0u32..35,
        ) {
            let range = start..start + length;
            let expected: BTreeSet<_> = events.iter()
                .filter(|e| range.contains(&e.0)).map(|e| e.2).collect();
            let log = PurchaseHistory::new(256, events).unwrap();
            let actual = log.purchased_items(range).unwrap();
            prop_assert!(actual.into_iter().eq(expected));
        }
    }
}
