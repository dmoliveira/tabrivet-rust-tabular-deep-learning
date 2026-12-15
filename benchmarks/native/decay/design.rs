//! Experiment settings for the repeat-bonus study. Array order is
//! part of the format: see benchmarks/decay-protocol.md.
pub const LINKS: usize = 20;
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
