//! A shuffle group is a set of input columns. Ranking query boundaries
//! independently determine which rows can serve as donors.
use super::{Channels, Metrics, Profile, channels};
use crate::config::MAX_FEATURES;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// Validation sensitivity to moving related inputs together.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupedPermutationImportance {
    /// Rows read, including rows outside the uniform sample.
    pub rows_seen: u64,
    pub seed: u64,
    pub repeats: usize,
    /// Computed on the same rows as every shuffle.
    pub baseline: Metrics,
    /// Descending mean loss increase, preserving request order on ties.
    pub groups: Vec<PermutationGroupEffect>,
}

/// One experiment: all these features come from the same donor row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PermutationGroupEffect {
    /// Input names in the requested order.
    pub features: Vec<String>,
    /// Mean change in selection loss. Positive means worse after shuffling.
    pub loss_increase: f64,
    /// Population standard deviation over shuffles of the fixed sample.
    pub stddev: f64,
    /// Loss increases in draw order. Compare the same index across groups
    /// to use identical donor rows, including within each ranking query.
    pub per_shuffle: Vec<f64>,
}

// Resolve names once before opening the CSV. Overlap between experiments
// is useful (weight vs horsepower vs the pair); duplicate sets are not.
pub(super) fn resolve(profile: &Profile, groups: &[&[&str]]) -> Result<Vec<Vec<Channels>>> {
    const MAX_MEMBERS: usize = 4 * MAX_FEATURES;
    ensure!(
        (1..=MAX_FEATURES).contains(&groups.len()),
        "expected 1..{MAX_FEATURES} shuffle groups"
    );
    let inputs = channels(profile)
        .enumerate()
        .map(|(i, (name, columns))| (name, (i, columns)))
        .collect::<HashMap<_, _>>();
    let mut seen = HashSet::new();
    let mut remaining = MAX_MEMBERS;
    groups
        .iter()
        .map(|group| {
            ensure!(!group.is_empty(), "empty shuffle group");
            remaining = remaining.checked_sub(group.len()).with_context(|| {
                format!("shuffle groups exceed {MAX_MEMBERS} total feature names")
            })?;
            let mut key = Vec::with_capacity(group.len());
            let mut columns = Vec::with_capacity(group.len());
            for &name in *group {
                let &(i, cols) = inputs
                    .get(name)
                    .with_context(|| format!("unknown shuffle input: {name:?}"))?;
                key.push(i);
                columns.push(cols);
            }
            key.sort_unstable();
            ensure!(
                !key.windows(2).any(|p| p[0] == p[1]),
                "duplicate input in shuffle group"
            );
            ensure!(seen.insert(key), "duplicate shuffle group");
            Ok(columns)
        })
        .collect()
}
