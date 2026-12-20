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
    prefix_len: usize,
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
            prefix_len: 0,
            items: Vec::with_capacity(k),
            seen: HashSet::new(),
        })
    }

    /// Replace the history. Supply IDs oldest first, through the last
    /// observation available at prediction time. Returns newest first and
    /// clears any shared fallback added by [`Self::extend_prefix`].
    pub fn set_history(&mut self, history: &[u32]) -> &[u32] {
        self.items.clear();
        self.seen.clear();
        self.extend(history.iter().rev().copied());
        self.prefix_len = self.items.len();
        &self.items
    }

    /// Append a shared fallback once before building several related lists.
    /// Discard the last temporary fill, then keep the new distinct IDs in
    /// best-first order until the next [`Self::set_history`]. Repeated calls
    /// extend the prefix further, never displacing its existing items.
    ///
    /// ```
    /// use tabrivet::ranking::RecentItems;
    /// let mut shelf = RecentItems::new(4)?;
    /// shelf.set_history(&[2, 5]);
    /// assert_eq!(shelf.extend_prefix(&[5, 7]), [5, 2, 7]);
    /// assert_eq!(shelf.fill(&[2, 3]), [5, 2, 7, 3]); // popular clicks
    /// assert_eq!(shelf.fill(&[7, 9]), [5, 2, 7, 9]); // popular orders
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn extend_prefix(&mut self, common: &[u32]) -> &[u32] {
        self.fill(common);
        self.prefix_len = self.items.len();
        &self.items
    }

    /// Append unseen IDs in best-first order. Each call starts from the
    /// same shared prefix. A short or empty fallback may leave vacant slots.
    /// Before the first history this just takes distinct fallback IDs.
    pub fn fill(&mut self, fallback: &[u32]) -> &[u32] {
        self.fill_from([fallback])
    }

    /// Fill from several best-first lists in priority order. Reuse the
    /// same prefix for alternative lists without joining them in memory.
    /// For example, try [`super::NextItems::after`] before popularity.
    pub fn fill_from<'a>(&mut self, sources: impl IntoIterator<Item = &'a [u32]>) -> &[u32] {
        if !self.seen.is_empty() {
            for id in &self.items[self.prefix_len..] {
                self.seen.remove(id);
            }
        }
        self.items.truncate(self.prefix_len);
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
    fn common_sources_replace_only_the_temporary_suffix() -> Result<()> {
        for k in [1, 20, 32, 33, 256] {
            let mut shelf = RecentItems::new(k)?;
            let history = [2, 8, 2, u32::MAX];
            let common = [99, 8, 99, 0];
            let second: Vec<_> = (0..40).rev().collect();
            shelf.set_history(&history);
            shelf.fill(&[1, 99, 41]);
            shelf.extend_prefix(&common);
            shelf.fill(&[51, 44, 32]);
            shelf.extend_prefix(&second);
            for tail in [&[51, 99, 44, 32][..], &[0, 50, 41], &[]] {
                let mut seen = HashSet::new();
                let expected: Vec<_> = history
                    .iter()
                    .rev()
                    .chain(&common)
                    .chain(&second)
                    .chain(tail)
                    .copied()
                    .filter(|&item| seen.insert(item))
                    .take(k)
                    .collect();
                assert_eq!(shelf.fill(tail), expected);
            }
            assert!(shelf.set_history(&[]).is_empty());
            assert_eq!(shelf.fill(&[99]), [99]);
        }
        Ok(())
    }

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
