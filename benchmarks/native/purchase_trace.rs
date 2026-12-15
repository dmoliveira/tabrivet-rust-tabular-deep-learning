//! Shared format for paired purchase studies. The protocol of each study
//! fixes the order and number of policies, including any diagnostic ones.
use serde::{Deserialize, Serialize};

pub const BUDGET: usize = 64 << 20;
pub const HALF_LIFE: u32 = 60;
pub const POOL: usize = 50;

#[derive(Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    bound(
        serialize = "[List; N]: Serialize",
        deserialize = "[List; N]: Deserialize<'de>"
    )
)]
pub struct Query<const N: usize> {
    pub shopper: u64,
    pub gap: u32,
    pub history: Vec<u32>,
    pub labels: Vec<u32>,
    pub lists: [List; N],
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct List {
    pub ids: Vec<u32>,
    /// NDCG@10 and recall@50; neither is defined without labels.
    pub scores: Option<[f64; 2]>,
}
