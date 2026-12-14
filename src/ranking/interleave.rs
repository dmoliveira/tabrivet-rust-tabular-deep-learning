//! Mix two independent rankings without comparing their score scales.
use anyhow::{Result, ensure};
use std::collections::HashSet;

/// Reserve every `every`th position for a second best-first list. For
/// example, `every = 3` gives the second source priority at 3, 6, 9, …
/// Fall back to the other source when needed. Skip IDs already displayed,
/// even duplicates within one source. Empty rows keep their place.
///
/// Pass two collections with the same number and order of queries, e.g.
/// results of [`crate::baskets::Snapshot::rerank_pools`]. IDs must refer
/// to the same catalog. Only their order matters. If IDs are unique within
/// each source, its first `k` suffice. Scratch holds at most `k` seen IDs.
/// Use `1 <= every <= k <= 65_536`.
///
/// ```
/// use tabrivet::ranking::interleave_lists;
/// let favorites = [vec![7, 3, 9], vec![]];
/// let discoveries = [vec![7, 5, 3], vec![8]];
/// let display = interleave_lists(&favorites, &discoveries, 2, 4)?;
/// assert_eq!(display.collect::<Vec<_>>(), [vec![7, 5, 3, 9], vec![8]]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn interleave_lists(
    main: impl IntoIterator<Item: AsRef<[u32]>, IntoIter: ExactSizeIterator>,
    alternate: impl IntoIterator<Item: AsRef<[u32]>, IntoIter: ExactSizeIterator>,
    every: usize,
    k: usize,
) -> Result<impl ExactSizeIterator<Item = Vec<u32>>> {
    let mut slots = Slots::new(every, k)?;
    let (main, alternate) = (main.into_iter(), alternate.into_iter());
    ensure!(main.len() == alternate.len(), "shortlist count mismatch");
    Ok(main
        .zip(alternate)
        .map(move |(a, b)| slots.mix([a.as_ref().iter().copied(), b.as_ref().iter().copied()])))
}

pub(crate) struct Slots {
    every: usize,
    k: usize,
    seen: HashSet<u32>,
}

impl Slots {
    pub(crate) fn new(every: usize, k: usize) -> Result<Self> {
        ensure!((1..=65_536).contains(&k), "top-k must be 1..65536");
        ensure!((1..=k).contains(&every), "slot interval must be in 1..=k");
        Ok(Self {
            every,
            k,
            seen: HashSet::new(),
        })
    }

    pub(crate) fn mix(&mut self, mut lists: [impl ExactSizeIterator<Item = u32>; 2]) -> Vec<u32> {
        self.seen.clear();
        let capacity = lists[0].len().saturating_add(lists[1].len()).min(self.k);
        let mut result = Vec::with_capacity(capacity);
        for position in 1..=capacity {
            let first = usize::from(position % self.every == 0);
            let mut next = |index: usize| {
                lists[index].find(|&id| {
                    // A small shelf already fits in one cache line.
                    if capacity <= 16 {
                        !result.contains(&id)
                    } else {
                        self.seen.insert(id)
                    }
                })
            };
            let Some(id) = next(first).or_else(|| next(1 - first)) else {
                break;
            };
            result.push(id);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_interleave_matches_independent_prefixes() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Interleave.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        let mut lines = text.lines();
        let order = |ids: [u32; 4], mask: u32| {
            ids.into_iter()
                .filter(|i| mask & (1 << i) != 0)
                .collect::<Vec<_>>()
        };
        for a in 0..16 {
            let primary = order([2, 0, 3, 1], a);
            for b in 0..16 {
                let other = order([3, 0, 1, 2], b);
                for k in 1..=5 {
                    for m in 1..=k {
                        let fields = lines
                            .next()
                            .unwrap_or_default()
                            .split_whitespace()
                            .map(str::parse::<u32>)
                            .collect::<Result<Vec<_>, _>>()?;
                        assert_eq!(&fields[..4], [a, b, k as u32, m as u32]);
                        let top = [&primary, &other].map(|row| &row[..row.len().min(k)]);
                        let ids = interleave_lists([top[0]], [top[1]], m, k)?.next().unwrap();
                        assert_eq!(ids, fields[4..]);
                    }
                }
            }
        }
        assert!(lines.next().is_none());
        Ok(())
    }

    proptest! {
        #[test]
        fn duplicates_never_consume_slots(
            pairs in prop::collection::vec((
                prop::collection::vec(0u32..48, 0..80),
                prop::collection::vec(0u32..48, 0..80)
            ), 1..8),
            k in 1usize..60, gap in 0usize..60,
        ) {
            let every = gap % k + 1;
            let rows = interleave_lists(pairs.iter().map(|x| &x.0), pairs.iter().map(|x| &x.1), every, k).unwrap();
            for (got, (main, alt)) in rows.zip(&pairs) {
                let mut expected = vec![];
                for pos in 1..=k {
                    let (a,b) = if pos % every == 0 { (alt,main) } else { (main,alt) };
                    if let Some(&id) = a.iter().chain(b).find(|&x| !expected.contains(x)) {
                        expected.push(id);
                    }
                }
                prop_assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn check_alignment_and_slot_limits_before_reading() {
        assert!(interleave_lists([[1]], [[2], [3]], 1, 2).is_err());
        for (every, k) in [(0, 1), (2, 1), (1, 0), (1, 65_537)] {
            assert!(interleave_lists([[1]], [[2]], every, k).is_err());
        }
    }
}
