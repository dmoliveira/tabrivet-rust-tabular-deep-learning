use anyhow::Result;
use std::collections::HashSet;

/// Recommend the last `k` distinct items, then fill unused slots without
/// displacing them. Reuse the same buffers across histories and fallbacks.
/// IDs are opaque: filter unavailable products in both inputs first.
///
/// ```
/// use tabrivet::ranking::RecentItems;
/// let mut shelf = RecentItems::new(4)?;
/// // Oldest to newest. A second visit moves 8 to the front.
/// assert_eq!(shelf.set_history(&[8, 3, 8]), [8, 3]);
/// assert_eq!(shelf.fill(&[3, 5, 5, 6]), [8, 3, 5, 6]);
/// // Try another fallback for the same user. The previous fill is gone.
/// assert_eq!(shelf.fill(&[7]), [8, 3, 7]);
/// shelf.set_history(&[]);
/// assert_eq!(shelf.fill(&[2, 5]), [2, 5]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct RecentItems {
    k: usize,
    recent: usize,
    items: Vec<u32>,
    seen: HashSet<u32>,
}

impl RecentItems {
    /// Reserve a shelf of 1–65,536 IDs. Storage is O(k), independent of
    /// the largest item ID and the length of a shopper's history.
    pub fn new(k: usize) -> Result<Self> {
        super::check_k(k)?;
        Ok(Self {
            k,
            recent: 0,
            items: Vec::with_capacity(k),
            seen: HashSet::new(),
        })
    }

    /// Replace the history. Supply IDs oldest first, through the last
    /// observation available at prediction time. Returns newest first.
    pub fn set_history(&mut self, history: &[u32]) -> &[u32] {
        self.items.clear();
        self.seen.clear();
        self.extend(history.iter().rev().copied());
        self.recent = self.items.len();
        &self.items
    }

    /// Append unseen IDs in best-first order. Each call starts from the
    /// same recent prefix. A short or empty fallback may leave vacant slots.
    /// Before the first history this just takes distinct fallback IDs.
    pub fn fill(&mut self, fallback: &[u32]) -> &[u32] {
        self.fill_from([fallback])
    }

    /// Fill from several best-first lists in priority order. Reuse the
    /// same history for alternative lists without joining them in memory.
    /// For example, try [`super::NextItems::after`] before popularity.
    pub fn fill_from<'a>(&mut self, sources: impl IntoIterator<Item = &'a [u32]>) -> &[u32] {
        if !self.seen.is_empty() {
            for id in &self.items[self.recent..] {
                self.seen.remove(id);
            }
        }
        self.items.truncate(self.recent);
        for list in sources {
            self.extend(list.iter().copied());
            if self.items.len() == self.k {
                break;
            }
        }
        &self.items
    }

    fn extend(&mut self, source: impl Iterator<Item = u32>) {
        if self.items.len() == self.k {
            return;
        }
        for id in source {
            // Short shelves can scan the output directly without a second allocation.
            let fresh = if self.k <= 32 {
                !self.items.contains(&id)
            } else {
                self.seen.insert(id)
            };
            if fresh {
                self.items.push(id);
                if self.items.len() == self.k {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filling_never_evicts_a_repeat_or_carries_items_to_the_next_list() -> Result<()> {
        for k in [0, 65_537, usize::MAX] {
            assert!(RecentItems::new(k).is_err());
        }
        for k in [1, 20, 32, 33, 65_536] {
            let mut shelf = RecentItems::new(k)?;
            let items: Vec<_> = (0..100).chain([u32::MAX, 0, 0]).collect();
            let expected: Vec<_> = [0, u32::MAX]
                .into_iter()
                .chain((1..100).rev())
                .take(k)
                .collect();
            assert_eq!(shelf.set_history(&items), expected);
            assert!(shelf.fill(&[0, 102]).starts_with(&expected));
            assert_eq!(shelf.fill(&[]), expected);
            assert_eq!(shelf.set_history(&[102]), [102]);
            let filled = &[102, 0, u32::MAX][..k.min(3)];
            assert_eq!(shelf.fill(&[0, 0, 102, u32::MAX]), filled);
            assert_eq!(shelf.fill(&[0, u32::MAX]), filled);
            assert_eq!(shelf.fill_from([&[102, 0][..], &[0, u32::MAX]]), filled);
            assert_eq!(shelf.fill_from([]), [102]);
            assert!(shelf.set_history(&[]).is_empty());
            assert_eq!(shelf.fill(&[u32::MAX]), [u32::MAX]);
        }
        Ok(())
    }
}
