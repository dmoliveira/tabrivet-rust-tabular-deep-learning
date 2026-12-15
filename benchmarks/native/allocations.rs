//! Shared calibration controls for allocation probes. Not linked into timers.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use stats_alloc::{INSTRUMENTED_SYSTEM, Stats, StatsAlloc};
use std::{alloc::System, hint::black_box};

#[global_allocator]
pub static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

pub fn controls<T>(items: &[T]) -> Result<()> {
    let before = ALLOCATOR.stats();
    for item in items {
        black_box(item);
    }
    ensure!(ALLOCATOR.stats() == before, "non-quiet traversal");
    let mut probe = vec![0u8; black_box(64)];
    probe.reserve(black_box(probe.capacity()));
    drop(black_box(probe));
    let diff = ALLOCATOR.stats() - before;
    ensure!(
        diff.allocations > 0 && diff.reallocations > 0 && diff.deallocations > 0,
        "allocator control failed"
    );
    Ok(())
}

pub fn events(s: Stats) -> Value {
    json!({
        "allocations": s.allocations, "reallocations": s.reallocations, "frees": s.deallocations,
        "allocated_bytes": s.bytes_allocated, "freed_bytes": s.bytes_deallocated
    })
}
