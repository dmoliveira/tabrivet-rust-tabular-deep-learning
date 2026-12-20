//! First-order successor lists over session-local product changes.
use super::{Entry, TopK, check_k};
use anyhow::{Result, ensure};

/// Rank the products observed immediately after each item in training.
/// Self-transitions do not count. Rank by frequency, then smaller ID.
/// Queries borrow a precomputed list and allocate nothing.
///
/// ```
/// use tabrivet::ranking::{NextItems, RecentItems};
/// // Three independent sessions: 0→2→1, 0→1 and 0→2.
/// let events = [0, 2, 1, 0, 1, 0, 2];
/// let budget = NextItems::fit_bytes(5, events.len(), 3)?;
/// let next = NextItems::fit(5, &[0, 3, 5, 7], &events, 3, budget)?;
/// assert_eq!(next.after(0), [2, 1]);
/// assert!(next.after(1).is_empty()); // no edge across sessions
/// let mut shelf = RecentItems::new(4)?;
/// shelf.set_history(&[2, 0]);
/// assert_eq!(shelf.fill_from([next.after(0), &[3, 4]]), [0, 2, 1, 3]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct NextItems {
    offsets: Vec<u32>,
    items: Vec<u32>,
    transitions: usize,
}

impl NextItems {
    /// Upper bound for new numeric buffers, including the returned index.
    /// One u32 per catalog offset, event and retained link, plus one top-k
    /// heap. Excludes inputs, stack, allocator overhead and spare capacity.
    pub fn fit_bytes(catalog: usize, events: usize, k: usize) -> Result<usize> {
        check_k(k)?;
        ensure!(
            (1..=u32::MAX as usize).contains(&catalog) && events <= u32::MAX as usize,
            "expected a nonempty catalog and at most u32::MAX items and events"
        );
        let links = events.min(catalog.saturating_mul(k));
        let bytes = (catalog as u64 + 1 + events as u64 + links as u64) * 4
            + (k * size_of::<Entry<u32>>()) as u64;
        ensure!(bytes <= isize::MAX as u64, "successor index size overflow");
        Ok(bytes as usize)
    }

    /// Supply chronological training histories as flat zero-based item IDs,
    /// with nondecreasing session offsets from zero through `items.len()`.
    /// Empty histories are allowed. Reserve targets before fitting. A pair
    /// seen several times in one history contributes once per occurrence.
    /// Keep at most `k` different successors per item (`1..=65_536`).
    pub fn fit(
        catalog: usize,
        offsets: &[usize],
        items: &[u32],
        k: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let bytes = Self::fit_bytes(catalog, items.len(), k)?;
        ensure!(bytes <= max_bytes, "successor fit needs {bytes} bytes");
        ensure!(
            offsets.first() == Some(&0)
                && offsets.last() == Some(&items.len())
                && offsets.is_sorted(),
            "invalid history offsets"
        );
        ensure!(
            items.iter().all(|&id| (id as usize) < catalog),
            "item outside catalog"
        );
        let changes = || {
            offsets
                .windows(2)
                .flat_map(|span| items[span[0]..span[1]].windows(2))
                .filter(|pair| pair[0] != pair[1])
        };
        // Scatter the destinations into rows by source. Event count bounds
        // every cursor, so one u32 per item suffices even for a large catalog.
        let mut starts = Vec::new();
        starts.try_reserve_exact(catalog + 1)?;
        starts.resize(catalog + 1, 0u32);
        for pair in changes() {
            starts[pair[0] as usize + 1] += 1;
        }
        for i in 1..=catalog {
            starts[i] += starts[i - 1];
        }
        let transitions = starts[catalog] as usize;
        let mut destinations = Vec::new();
        destinations.try_reserve_exact(transitions)?;
        destinations.resize(transitions, 0u32);
        for pair in changes() {
            let cursor = &mut starts[pair[0] as usize];
            destinations[*cursor as usize] = pair[1];
            *cursor += 1;
        }

        // Cursors now mark row ends. Consume them in order, replacing them
        // with compact offsets. A ranked row cannot overtake the next input.
        let mut top = TopK::reserved(k)?;
        let (mut begin, mut written) = (0, 0);
        for cursor in &mut starts[..catalog] {
            let end = *cursor as usize;
            *cursor = written as u32;
            let row = &mut destinations[begin..end];
            row.sort_unstable();
            for group in row.chunk_by(|a, b| a == b) {
                // Ascending IDs give TopK its stable tie order.
                top.add(group.len() as f64, group[0])?;
            }
            top.with_sorted(|ranked| {
                for entry in ranked {
                    destinations[written] = entry.value;
                    written += 1;
                }
            });
            begin = end;
        }
        starts[catalog] = written as u32;
        // Release the event-sized buffer even when many transitions repeat.
        let mut links = Vec::new();
        links.try_reserve_exact(written)?;
        links.extend_from_slice(&destinations[..written]);
        Ok(Self {
            offsets: starts,
            items: links,
            transitions,
        })
    }

    /// Return the ranked successors, or an empty list for an unknown item
    /// or one with no outgoing changes. No popularity fallback is implicit.
    pub fn after(&self, item: u32) -> &[u32] {
        let i = item as usize;
        if i >= self.offsets.len() - 1 {
            return &[];
        }
        &self.items[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    /// Number of adjacent item changes observed, before counting and top-k.
    pub fn transitions(&self) -> usize {
        self.transitions
    }

    /// Logical bytes in the fitted offsets and item IDs.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(self.offsets.as_slice()) + size_of_val(self.items.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::cmp::Reverse;

    #[test]
    fn rejects_bad_spans_ids_and_budgets() -> Result<()> {
        for k in [0, 65_537] {
            assert!(NextItems::fit_bytes(2, 0, k).is_err());
        }
        assert!(NextItems::fit_bytes(0, 0, 1).is_err());
        assert!(NextItems::fit_bytes(usize::MAX, 1, 1).is_err());
        for offsets in [&[][..], &[1, 2], &[0, 1], &[0, 3, 2]] {
            assert!(NextItems::fit(2, offsets, &[1, 0], 1, 1024).is_err());
        }
        assert!(NextItems::fit(2, &[0, 1], &[2], 1, 1024).is_err());
        let budget = NextItems::fit_bytes(2, 4, 1)?;
        assert!(NextItems::fit(2, &[0, 4], &[1, 1, 0, 1], 1, budget - 1).is_err());
        let index = NextItems::fit(2, &[0, 4], &[1, 1, 0, 1], 1, budget)?;
        assert_eq!(index.transitions(), 2);
        assert_eq!(index.storage_bytes(), 20);
        assert!(index.after(u32::MAX).is_empty());
        Ok(())
    }

    proptest! {
        #[test]
        fn matches_dense_counts(
            histories in prop::collection::vec(prop::collection::vec(0u32..12, 0..48), 0..20),
            k in 1usize..16,
        ) {
            let mut matrix = [[0usize; 12]; 12];
            let mut items = vec![];
            let mut offsets = vec![0];
            for history in histories {
                for pair in history.windows(2) {
                    if pair[0] != pair[1] {
                        matrix[pair[0] as usize][pair[1] as usize] += 1;
                    }
                }
                items.extend(history);
                offsets.push(items.len());
            }
            let index = NextItems::fit(12, &offsets, &items, k, usize::MAX).unwrap();
            prop_assert_eq!(index.transitions(), matrix.iter().flatten().sum::<usize>());
            for (source, row) in matrix.iter().enumerate() {
                let mut ids: Vec<_> = (0..12u32).filter(|&i| row[i as usize] > 0).collect();
                ids.sort_by_key(|&i| (Reverse(row[i as usize]), i));
                ids.truncate(k);
                prop_assert_eq!(index.after(source as u32), ids);
            }
        }
    }
}
