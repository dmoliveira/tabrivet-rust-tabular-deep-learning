//! Deterministic splits by exact group IDs or by time.
mod crossed;
mod file;
#[cfg(test)]
mod tests;
mod time;

use anyhow::{Context, Result, ensure};
pub use crossed::{CrossedRole, CrossedSplit, CrossedSummary};
pub(crate) use file::GroupCounts;
pub(super) use file::write_row;
pub use file::{BinaryBalance, BinaryCoverage, BinaryPlan, ClassCounts, CsvFolds, FoldSummary};
pub use file::{LinkAudit, LinkedPlan, MissingLink, SharedLinkAudit};
use serde::Serialize;
use std::{
    borrow::Borrow,
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
};
pub use time::{
    CsvTimeFolds, LabelAudit, LabelCounts, LabelReport, LabelWindow, TimeAxis, TimeOrder,
    TimeSplit, TimeSummary, TimeUnit, TimeWindow,
};

/// Validation size when this fold is held out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct FoldSize {
    pub groups: usize,
    pub rows: u64,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Group {
    rows: u64,
    fold: usize,
}

/// A deterministic partition of distinct, ordered IDs. Each ID has one
/// validation fold. All other folds supply its training rows.
///
/// Process the largest groups first. Break equal-size ties by a seeded
/// permutation of the IDs' sorted ranks. Assign each group to the fold
/// with the fewest rows, preferring its lowest zero-based index on ties.
/// The heaviest and lightest folds differ by at most the largest group.
/// This balances row counts, not class frequencies or time periods.
///
/// ```
/// use tabrivet::data::GroupFolds;
/// let plan = GroupFolds::from_counts([("a", 8), ("b", 5), ("c", 3)], 2, 42)?;
/// assert_eq!(plan.sizes()[0].rows, 8);
/// assert_eq!(plan.sizes()[1].rows, 8);
/// assert_eq!(plan.fold("c"), Some(1));
/// assert_eq!(plan.group_rows("c"), Some(3));
/// assert_eq!(plan.fold("unknown"), None);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct GroupFolds<K> {
    groups: BTreeMap<K, Group>,
    sizes: Vec<FoldSize>,
    largest: u64,
}

// SplitMix64, indexed by sorted key rank. Both multipliers are odd and
// xor-shifts invertible: different ranks cannot collide. Never hash the ID.
fn tie(seed: u64, rank: usize) -> u64 {
    let mut x = seed.wrapping_add((rank as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl<K: Ord> GroupFolds<K> {
    /// Supply one positive count per distinct ID in any order, and at least
    /// two folds. There must be at least as many IDs as folds and the total
    /// row count must fit in `u64`. Space is linear in distinct IDs.
    pub fn from_counts(
        counts: impl IntoIterator<Item = (K, u64)>,
        folds: usize,
        seed: u64,
    ) -> Result<Self> {
        ensure!(folds >= 2, "expected at least two folds");
        let mut groups = BTreeMap::new();
        let mut total = 0u64;
        for (key, rows) in counts {
            ensure!(rows > 0, "group counts must be positive");
            total = total
                .checked_add(rows)
                .context("group row count overflow")?;
            ensure!(
                groups.insert(key, Group { rows, fold: 0 }).is_none(),
                "duplicate group ID"
            );
        }
        Self::assign(groups, folds, seed)
    }

    // Both constructors check positive counts, total rows and minimum k.
    fn assign(mut groups: BTreeMap<K, Group>, folds: usize, seed: u64) -> Result<Self> {
        ensure!(
            groups.len() >= folds,
            "need at least {folds} distinct groups"
        );
        let mut order: Vec<_> = groups
            .values_mut()
            .enumerate()
            .map(|(rank, group)| (tie(seed, rank), group))
            .collect();
        order.sort_unstable_by_key(|(tie, group)| (Reverse(group.rows), *tie));
        let largest = order[0].1.rows;
        let mut sizes = vec![FoldSize::default(); folds];
        let mut heap: BinaryHeap<_> = (0..folds).map(|id| Reverse((0u64, id))).collect();
        for (_, group) in order {
            let mut lightest = heap.peek_mut().expect("at least two folds");
            let Reverse((load, id)) = *lightest;
            group.fold = id;
            sizes[id].groups += 1;
            sizes[id].rows = load + group.rows; // bounded by the checked total
            *lightest = Reverse((sizes[id].rows, id));
        }
        Ok(Self {
            groups,
            sizes,
            largest,
        })
    }

    /// Zero-based validation fold of this exact key, or `None` for a new ID.
    pub fn fold<Q: Ord + ?Sized>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
    {
        self.groups.get(key).map(|g| g.fold)
    }

    /// Number of source rows with this exact ID, or `None` for a new ID.
    /// The reciprocal gives each group one vote across all of its rows.
    pub fn group_rows<Q: Ord + ?Sized>(&self, key: &Q) -> Option<u64>
    where
        K: Borrow<Q>,
    {
        self.groups.get(key).map(|g| g.rows)
    }

    /// Per-fold group and row counts, indexed by zero-based validation fold.
    pub fn sizes(&self) -> &[FoldSize] {
        &self.sizes
    }

    /// Largest group in rows. Bounds the size gap for [`Self::from_counts`].
    pub fn largest_group(&self) -> u64 {
        self.largest
    }

    /// Visit each distinct ID and its validation fold once, in key order.
    pub fn assignments(&self) -> impl ExactSizeIterator<Item = (&K, usize)> {
        self.groups.iter().map(|(id, g)| (id, g.fold))
    }
}
