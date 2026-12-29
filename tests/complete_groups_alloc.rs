use anyhow::Result;
use stats_alloc::{INSTRUMENTED_SYSTEM, StatsAlloc};
use std::alloc::System;
use tabrivet::matrix::{CompleteGroupRobust, DenseMatrix};

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn successful_normalization_allocates_only_the_budgeted_buffers() -> Result<()> {
    let rows = 1000;
    let width = 8;
    let x = DenseMatrix::from_flat(width, (0..rows * width).map(|i| (i % 37) as f32).collect())?;
    let groups: Vec<i64> = (0..rows).map(|i| (i % 17) as i64 * 1_000_003).collect();
    let options = CompleteGroupRobust {
        mad_scale: 1.4826,
        scale_floor: 0.1,
        clip: 2.,
        recenter: true,
    };
    let budget = x.complete_group_robust_bytes(&groups)?;
    let before = ALLOCATOR.stats();
    let result = x.normalize_complete_groups(&groups, options, budget)?;
    let used = (ALLOCATOR.stats() - before).bytes_allocated;
    assert_eq!(used, budget);
    assert_eq!(result.shape(), x.shape());
    Ok(())
}
