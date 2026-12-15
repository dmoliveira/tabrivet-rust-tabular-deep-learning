//! Shared experiment settings and the offline trace format. Array order is
//! part of the format: see benchmarks/decay-protocol.md.
use serde::{Deserialize, Serialize};

pub const BUDGET: usize = 64 << 20;
pub const HALF_LIFE: u32 = 60;
pub const LINKS: usize = 20;
pub const POOL: usize = 50;
pub const GRID: [f32; 5] = [0., 0.1, 0.25, 0.5, 1.];
pub const RULES: [&str; 3] = ["count", "decay", "scale"];
pub const METHODS: [&str; 7] = [
    "count",
    "decay",
    "scale",
    "votes",
    "count_one",
    "history",
    "reserved",
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub shopper: u64,
    pub gap: u32,
    pub history: Vec<u32>,
    pub labels: Vec<u32>,
    pub lists: [List; METHODS.len()],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct List {
    pub ids: Vec<u32>,
    /// NDCG@10 and recall@50; neither is defined without labels.
    pub scores: Option<[f64; 2]>,
}
