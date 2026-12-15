//! Keep one chronological slice per shopper. A cutoff borrows the start
//! of each slice; a label window borrows the following span.
use anyhow::{Result, ensure};

type Event = (u32, u64, usize);
pub(super) type Purchase = (u32, u32); // day, item

pub(super) struct Purchases {
    // Ascending shopper ID and exclusive end in `visits`. No empty rows.
    shoppers: Vec<(u64, usize)>,
    visits: Vec<Purchase>,
}

impl Purchases {
    pub(super) fn new(events: impl IntoIterator<Item = Event>, columns: usize) -> Result<Self> {
        let mut events: Vec<_> = events.into_iter().collect();
        let mut low = u64::MAX;
        let mut high = 0;
        for &(_, id, item) in &events {
            ensure!(item < columns, "unknown item index");
            low = low.min(id);
            high = high.max(id);
        }
        // Count and scatter only when the offsets cost at most one usize
        // per event. Never size an allocation from an arbitrary shopper ID.
        if !events.is_empty() && high - low < events.len() as u64 {
            return Ok(Self::group(events, low, (high - low) as usize + 1));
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
            .map(|(day, _, i)| (day, i as u32))
            .collect();
        Ok(Self { shoppers, visits })
    }

    fn group(events: Vec<Event>, low: u64, span: usize) -> Self {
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
        let mut visits = vec![(0, 0); events.len()];
        for (day, id, i) in events {
            let next = &mut offsets[(id - low) as usize];
            visits[*next] = (day, i as u32);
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
        Self { shoppers, visits }
    }

    /// Same eligibility and row order for both sides of the cutoff.
    pub(super) fn split(
        &self,
        cutoff: u32,
    ) -> impl Iterator<Item = (u64, &[Purchase], &[Purchase])> {
        let mut start = 0;
        self.shoppers.iter().filter_map(move |&(id, end)| {
            let row = &self.visits[start..end];
            start = end;
            if row[0].0 >= cutoff {
                return None;
            }
            let (past, future) = row.split_at(row.partition_point(|p| p.0 < cutoff));
            Some((id, past, future))
        })
    }
}

/// The 4,096-product catalog fits in 64 words and one mask of nonempty
/// words. Walk only set bits to emit sorted, unique CSR cells.
pub(super) struct Items {
    words: [u64; 64],
    active: u64,
}

impl Items {
    pub(super) const LIMIT: usize = 64 * 64;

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
