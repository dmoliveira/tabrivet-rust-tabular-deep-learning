//! One requested pair of independently fitted group holdouts.
use super::GroupFolds;
use anyhow::{Context, Result, anyhow, ensure};
use serde::Serialize;
use std::{borrow::Borrow, mem::size_of};

/// A row's role when one fold is held out on each axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[repr(u8)]
pub enum CrossedRole {
    /// Neither group is held out.
    Train,
    /// Only the left group is held out.
    LeftOnly,
    /// Only the right group is held out.
    RightOnly,
    /// Both groups are held out.
    Both,
}

/// Counts for one fold pair, including nominally familiar unsupported groups.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct CrossedSummary {
    pub train_rows: u64,
    pub left_only_rows: u64,
    pub right_only_rows: u64,
    pub both_rows: u64,
    /// Unheld left groups with no rows in the actual training partition.
    pub unsupported_left_groups: usize,
    /// Right-only rows whose unheld left group has no training support.
    pub unsupported_left_rows: u64,
    /// Unheld right groups with no rows in the actual training partition.
    pub unsupported_right_groups: usize,
    /// Left-only rows whose unheld right group has no training support.
    pub unsupported_right_rows: u64,
}

/// Roles and support counts for one pair of held-out folds.
///
/// A zero `train_rows` or `both_rows` is reported rather than silently
/// reassigning observations. One-axis rows never become joint-test rows.
/// Roles follow the supplied row order and contain no group IDs.
#[derive(Debug)]
pub struct CrossedSplit {
    roles: Vec<CrossedRole>,
    summary: CrossedSummary,
}

struct Seen<'a, K> {
    key: &'a K,
    expected: u64,
    observed: u64,
    fold: usize,
    supported: bool,
}

impl CrossedSplit {
    /// Logical bytes for row roles and the two per-group audit buffers.
    ///
    /// The input keys, fitted plans, allocator overhead, spare capacity,
    /// stack/inline state and any CSV decoder buffers are excluded.
    pub fn bytes(rows: usize, left_groups: usize, right_groups: usize) -> Result<usize> {
        let groups = left_groups
            .checked_add(right_groups)
            .context("crossed group count overflow")?;
        let group_bytes = groups
            .checked_mul(size_of::<Seen<'_, ()>>())
            .context("crossed group buffer size overflow")?;
        rows.checked_mul(size_of::<CrossedRole>())
            .and_then(|n| n.checked_add(group_bytes))
            .context("crossed buffer size overflow")
    }

    /// Apply two group plans to aligned key pairs without copying feature rows.
    ///
    /// Keys are exact; unknown keys, invalid fold indices and mismatched
    /// per-group row counts are errors. Group plans do not encode row
    /// identities or pairings, so the caller must align the two keys in each
    /// row. Use [`super::CsvFolds::crossed`] for a fingerprint-checked CSV.
    /// An empty string deliberately present in a generic plan is an ordinary
    /// key; the CSV adapter rejects empty IDs.
    pub fn from_rows<L, R, QL, QR>(
        left: &GroupFolds<L>,
        right: &GroupFolds<R>,
        left_fold: usize,
        right_fold: usize,
        rows: &[(&QL, &QR)],
        max_bytes: usize,
    ) -> Result<Self>
    where
        L: Ord + Borrow<QL>,
        R: Ord + Borrow<QR>,
        QL: Ord + ?Sized,
        QR: Ord + ?Sized,
    {
        let mut tracker = Tracker::new(left, right, left_fold, right_fold, rows.len(), max_bytes)?;
        for &(a, b) in rows {
            tracker.record(a, b)?;
        }
        tracker.finish_first()?;
        for &(a, b) in rows {
            tracker.audit_row(a, b)?;
        }
        tracker.finish()
    }

    /// Roles in the same order as the source rows.
    pub fn roles(&self) -> impl ExactSizeIterator<Item = CrossedRole> + '_ {
        self.roles.iter().copied()
    }

    /// Partition sizes and unsupported familiar-group counts.
    pub fn summary(&self) -> CrossedSummary {
        self.summary
    }
}

pub(super) struct Tracker<'a, L, R> {
    left: Vec<Seen<'a, L>>,
    right: Vec<Seen<'a, R>>,
    left_fold: usize,
    right_fold: usize,
    roles: Vec<CrossedRole>,
    rows: usize,
    audited: usize,
    summary: CrossedSummary,
}

fn total<K: Ord>(plan: &GroupFolds<K>) -> Result<u64> {
    plan.sizes().iter().try_fold(0_u64, |sum, fold| {
        sum.checked_add(fold.rows)
            .context("fold row count overflow")
    })
}

fn seen<K: Ord>(plan: &GroupFolds<K>) -> Result<Vec<Seen<'_, K>>> {
    let mut out = Vec::new();
    out.try_reserve_exact(plan.groups.len())?;
    for (key, group) in &plan.groups {
        out.push(Seen {
            key,
            expected: group.rows,
            observed: 0,
            fold: group.fold,
            supported: false,
        });
    }
    Ok(out)
}

fn locate<K, Q>(entries: &[Seen<'_, K>], value: &Q, axis: &str) -> Result<usize>
where
    K: Ord + Borrow<Q>,
    Q: Ord + ?Sized,
{
    entries
        .binary_search_by(|item| <K as Borrow<Q>>::borrow(item.key).cmp(value))
        .map_err(|_| anyhow!("unknown {axis} group"))
}

impl<'a, L: Ord, R: Ord> Tracker<'a, L, R> {
    pub(super) fn new(
        left: &'a GroupFolds<L>,
        right: &'a GroupFolds<R>,
        left_fold: usize,
        right_fold: usize,
        rows: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        ensure!(left_fold < left.sizes().len(), "left fold out of range");
        ensure!(right_fold < right.sizes().len(), "right fold out of range");
        let left_total = total(left)?;
        ensure!(
            left_total == total(right)? && usize::try_from(left_total)? == rows,
            "group plans and rows have incompatible counts"
        );
        let bytes = CrossedSplit::bytes(rows, left.groups.len(), right.groups.len())?;
        ensure!(bytes <= max_bytes, "crossed audit exceeds byte budget");
        let left = seen(left)?;
        let right = seen(right)?;
        let mut roles = Vec::new();
        roles.try_reserve_exact(rows)?;
        Ok(Self {
            left,
            right,
            left_fold,
            right_fold,
            roles,
            rows,
            audited: 0,
            summary: CrossedSummary::default(),
        })
    }

    fn indices<QL, QR>(&self, left: &QL, right: &QR) -> Result<(usize, usize)>
    where
        L: Borrow<QL>,
        R: Borrow<QR>,
        QL: Ord + ?Sized,
        QR: Ord + ?Sized,
    {
        Ok((
            locate(&self.left, left, "left")?,
            locate(&self.right, right, "right")?,
        ))
    }

    fn role(&self, left: usize, right: usize) -> CrossedRole {
        match (
            self.left[left].fold == self.left_fold,
            self.right[right].fold == self.right_fold,
        ) {
            (false, false) => CrossedRole::Train,
            (true, false) => CrossedRole::LeftOnly,
            (false, true) => CrossedRole::RightOnly,
            (true, true) => CrossedRole::Both,
        }
    }

    pub(super) fn record<QL, QR>(&mut self, left: &QL, right: &QR) -> Result<()>
    where
        L: Borrow<QL>,
        R: Borrow<QR>,
        QL: Ord + ?Sized,
        QR: Ord + ?Sized,
    {
        ensure!(self.roles.len() < self.rows, "too many crossed rows");
        let (a, b) = self.indices(left, right)?;
        ensure!(
            self.left[a].observed < self.left[a].expected
                && self.right[b].observed < self.right[b].expected,
            "group counts differ from fitted plans"
        );
        self.left[a].observed += 1;
        self.right[b].observed += 1;
        let role = self.role(a, b);
        match role {
            CrossedRole::Train => {
                self.summary.train_rows += 1;
                self.left[a].supported = true;
                self.right[b].supported = true;
            }
            CrossedRole::LeftOnly => self.summary.left_only_rows += 1,
            CrossedRole::RightOnly => self.summary.right_only_rows += 1,
            CrossedRole::Both => self.summary.both_rows += 1,
        }
        self.roles.push(role);
        Ok(())
    }

    pub(super) fn finish_first(&mut self) -> Result<()> {
        ensure!(
            self.roles.len() == self.rows
                && self.left.iter().all(|g| g.observed == g.expected)
                && self.right.iter().all(|g| g.observed == g.expected),
            "group counts differ from fitted plans"
        );
        self.summary.unsupported_left_groups = self
            .left
            .iter()
            .filter(|group| group.fold != self.left_fold && !group.supported)
            .count();
        self.summary.unsupported_right_groups = self
            .right
            .iter()
            .filter(|group| group.fold != self.right_fold && !group.supported)
            .count();
        Ok(())
    }

    pub(super) fn audit_row<QL, QR>(&mut self, left: &QL, right: &QR) -> Result<()>
    where
        L: Borrow<QL>,
        R: Borrow<QR>,
        QL: Ord + ?Sized,
        QR: Ord + ?Sized,
    {
        let (a, b) = self.indices(left, right)?;
        let role = self.role(a, b);
        ensure!(
            self.roles.get(self.audited) == Some(&role),
            "crossed rows changed"
        );
        match role {
            CrossedRole::RightOnly if !self.left[a].supported => {
                self.summary.unsupported_left_rows += 1;
            }
            CrossedRole::LeftOnly if !self.right[b].supported => {
                self.summary.unsupported_right_rows += 1;
            }
            _ => {}
        }
        self.audited += 1;
        Ok(())
    }

    pub(super) fn finish(self) -> Result<CrossedSplit> {
        ensure!(self.audited == self.rows, "incomplete crossed audit");
        Ok(CrossedSplit {
            roles: self.roles,
            summary: self.summary,
        })
    }
}
