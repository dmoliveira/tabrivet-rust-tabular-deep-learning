use anyhow::Result;
use stats_alloc::{INSTRUMENTED_SYSTEM, StatsAlloc};
use std::alloc::System;
use tabrivet::WeightedScores;

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn ordinary_weighted_reports_do_not_retain_prediction_rows() -> Result<()> {
    let mut scores = WeightedScores::classification(2)?;
    let before = ALLOCATOR.stats();
    for i in 0..60_000 {
        scores.push_probabilities(i % 2, &[0.4, 0.6], 1.)?;
    }
    let allocated = (ALLOCATOR.stats() - before).bytes_allocated;
    assert_eq!(allocated, 0);
    assert_eq!(scores.finish()?.metrics.rows(), 60_000);
    Ok(())
}
