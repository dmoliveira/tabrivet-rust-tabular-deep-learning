//! All nanosecond offsets share the producer's monotonic clock origin.
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trace {
    pub callers: usize,
    pub threads_per_call: usize,
    pub interval_us: u32,
    pub capacity: u32,
    /// In scheduled order. Index `i` starts at shopper `(4 * i) % rows`.
    pub calls: Vec<Call>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Call {
    pub scheduled_ns: u64,
    pub submitted_ns: u64,
    pub outcome: Outcome,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Outcome {
    Dropped,
    Completed { dispatch_ns: u64, finish_ns: u64 },
}
