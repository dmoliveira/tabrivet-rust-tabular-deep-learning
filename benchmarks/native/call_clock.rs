//! Outer-clock throughput and per-request latency use separate processes.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::time::Instant;

pub fn ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

pub fn measure<T>(
    inputs: &[T],
    passes: usize,
    histogram: bool,
    mut call: impl FnMut(&T) -> Result<()>,
) -> Result<Value> {
    ensure!(!inputs.is_empty() && (1..=1_000_000 / inputs.len()).contains(&passes));
    let calls = inputs.len() * passes;
    let mut samples = Vec::with_capacity(if histogram { calls } else { 0 });
    let start = Instant::now();
    if histogram {
        for _ in 0..passes {
            for input in inputs {
                let before = Instant::now();
                call(input)?;
                samples.push(ns(before));
            }
        }
    } else {
        for _ in 0..passes {
            for input in inputs {
                call(input)?;
            }
        }
    }
    let elapsed_ns = ns(start);
    samples.sort_unstable();
    let bins: Vec<_> = samples
        .chunk_by(|a, b| a == b)
        .map(|s| [s[0], s.len() as u64])
        .collect();
    Ok(json!({"calls": calls, "elapsed_ns": elapsed_ns, "bins": bins}))
}
