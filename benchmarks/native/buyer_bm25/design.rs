//! Trace order and settings from benchmarks/buyer-bm25-protocol.md.
#[path = "../buyer_design.rs"]
mod shared;
pub use shared::*;

pub const REHEARSAL: u32 = 243;
pub const K1: f64 = 1.2;
pub const B: f64 = 0.75;
pub const METHODS: [&str; 6] = [
    "cosine",
    "bm25",
    "votes",
    "binary",
    "cosine_text",
    "bm25_text",
];
pub const TIMED: [&str; 2] = [METHODS[0], METHODS[1]];
