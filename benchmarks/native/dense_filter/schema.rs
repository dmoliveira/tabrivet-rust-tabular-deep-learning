//! Shared trace and digest formats. No search or metrics in this module.
#[path = "../retail_rank.rs"]
mod rank;
pub use rank::{Pair, record, record_ids};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub const ITEMS: usize = 2877;
pub const WIDTH: usize = 1808;
pub const K: usize = 50;
pub const CUTOFFS: [u32; 2] = [243, 304];
pub const ELIGIBLE: [&str; 2] = [
    "6678caa204a82c744c0f08062bd965f4525a48c7442e059d7e5a2071d0b235d7",
    "7f4de67314a427fe12ca18d38a9a4416c99dd20c2407e880501a7b941d0ea37d",
];
pub const PRECISIONS: [&str; 2] = ["f32", "int8"];
pub const MODES: [&str; 2] = ["after", "within"];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inputs {
    pub cutoff: u32,
    pub shoppers: usize,
    pub products_sha256: String,
    pub profiles_sha256: String,
    pub eligible_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub shopper: u64,
    /// Product ID, distinct prior purchase days.
    pub history: Vec<(u32, u32)>,
    pub labels: Vec<u32>,
    /// [Float32, Int8] × [unfiltered top 50, eligible top 50].
    pub ranked: [[Vec<Pair>; 2]; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub inputs: Inputs,
    pub window_sha256: String,
    pub active: Vec<usize>,
    pub rows: Vec<Row>,
}

pub fn output(inputs: &Inputs, precision: usize, side: usize, bytes: usize, hash: Sha256) -> Value {
    json!({
        "inputs":inputs,"precision":PRECISIONS[precision],"mode":MODES[side],
        "index_bytes":bytes,"items":ITEMS,"width":WIDTH,"k":K,
        "answers_sha256":hex::encode(hash.finalize())
    })
}
