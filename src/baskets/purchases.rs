//! Keep one chronological slice per shopper. A cutoff borrows the start
//! of each slice; a label window borrows the following span.
use anyhow::{Result, ensure};
use std::{ops::Range, slice};

type Event = (u32, u64, usize);
type Purchase = (u32, u32); // day, item
type Shoppers = Vec<(u64, usize)>;
const ITEM_BITS: u32 = 12;
const ITEM_MASK: u32 = (1 << ITEM_BITS) - 1;

pub(super) struct Purchases {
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

impl Purchases {
    pub(super) fn new(events: impl IntoIterator<Item = Event>, columns: usize) -> Result<Self> {
        let events: Vec<_> = events.into_iter().collect();
        let mut low = u64::MAX;
        let mut high = 0;
        let mut last = 0;
        for &(day, id, item) in &events {
            ensure!(item < columns, "unknown item index");
            low = low.min(id);
            high = high.max(id);
            last = last.max(day);
        }
        let (shoppers, visits) = if last <= u32::MAX >> ITEM_BITS {
            let (rows, values) =
                Self::index(events, low, high, |day, item| (day << ITEM_BITS) | item);
            (rows, Storage::Packed(values))
        } else {
            let (rows, values) = Self::index(events, low, high, |day, item| (day, item));
            (rows, Storage::Wide(values))
        };
        Ok(Self { shoppers, visits })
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
            visits[start..end].sort_unstable();
            // Compact in place. The same item and day at the next shopper
            // boundary is a different purchase.
            for j in start..end {
                if j == start || visits[j] != visits[kept - 1] {
                    visits[kept] = visits[j];
                    kept += 1;
                }
            }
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

    pub(super) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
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
        bits(self.active).flat_map(|i| bits(self.words[i]).map(move |j| 64 * i + j))
    }
}
