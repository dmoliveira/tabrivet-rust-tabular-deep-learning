use anyhow::Result;
use stats_alloc::{INSTRUMENTED_SYSTEM, StatsAlloc};
use std::alloc::System;
use tabrivet::data::{CrossedSplit, GroupFolds};

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn one_fold_pair_uses_fixed_allocations_not_copies_per_row() -> Result<()> {
    for rows in [16_usize, 10_000] {
        let half = (rows / 2) as u64;
        let left =
            GroupFolds::from_counts([("A".to_owned(), half), ("B".to_owned(), half)], 2, 42)?;
        let right =
            GroupFolds::from_counts([("X".to_owned(), half), ("Y".to_owned(), half)], 2, 42)?;
        let pairs = (0..rows)
            .map(|i| match i % 4 {
                0 => ("A", "X"),
                1 => ("A", "Y"),
                2 => ("B", "X"),
                _ => ("B", "Y"),
            })
            .collect::<Vec<_>>();
        let budget = CrossedSplit::bytes(rows, 2, 2)?;
        let before = ALLOCATOR.stats();
        let split = CrossedSplit::from_rows(&left, &right, 0, 0, &pairs, budget)?;
        let allocated = ALLOCATOR.stats() - before;
        assert_eq!(split.roles().len(), rows);
        assert_eq!(allocated.allocations, 3);
        assert_eq!(allocated.reallocations, 0);
    }
    Ok(())
}
