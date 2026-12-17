//! Frozen ID order and per-row encoding shared by the two history studies.
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const BUDGET: usize = 64 << 20;

#[derive(Clone, Copy, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Query {
    Single,
    Mixed,
    All,
}

impl Query {
    pub fn ids(self, events: &[(u32, u64, usize)], cutoff: u32) -> Vec<u64> {
        match self {
            Self::Single => vec![0],
            Self::Mixed => vec![340, 0, 151, 209, 0, u64::MAX, 4276, 3976],
            Self::All => events
                .iter()
                .filter_map(|&(day, id, _)| (day < cutoff).then_some(id))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
        }
    }
}

pub fn record(hash: &mut Sha256, id: u64, row: &[(u32, f32)]) {
    hash.update(id.to_le_bytes());
    hash.update((row.len() as u32).to_le_bytes());
    for &(product, days) in row {
        hash.update(product.to_le_bytes());
        hash.update(days.to_le_bytes());
    }
}
