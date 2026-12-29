use anyhow::Result;
use stats_alloc::{INSTRUMENTED_SYSTEM, StatsAlloc};
use std::alloc::System;
use tabrivet::features::GapWindows;

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn carried_storage_and_streaming_allocations_do_not_grow_with_the_input() -> Result<()> {
    let before = ALLOCATOR.stats();
    let _single = GapWindows::<u64, u8>::new(1, 0)?;
    assert_eq!((ALLOCATOR.stats() - before).bytes_allocated, 0);

    let before = ALLOCATOR.stats();
    let _pair = GapWindows::<u64, u8>::new(2, 1)?;
    let allocated = ALLOCATOR.stats() - before;
    assert_eq!(allocated.allocations, 1);
    assert_eq!(allocated.bytes_allocated, 1);

    for rows in [10_000_usize, 1_000_000] {
        let width = 4;
        let budget = GapWindows::<u64, usize>::bytes(width)?;
        let before = ALLOCATOR.stats();
        let mut stream = GapWindows::new(width, budget)?;
        let allocated = ALLOCATOR.stats() - before;
        assert_eq!(allocated.allocations, 1);
        assert_eq!(allocated.bytes_allocated, budget);
        assert_eq!(allocated.reallocations, 0);

        let before = ALLOCATOR.stats();
        let mut count = 0;
        let mut checksum = 0_usize;
        for i in 0..rows {
            let session = (i / 10_000) as u64;
            let tick = (i % 10_000) as u64;
            stream.push(
                session,
                tick,
                (!i.is_multiple_of(97)).then_some(i),
                |window| {
                    count += 1;
                    for &value in window {
                        checksum = checksum.wrapping_add(value);
                    }
                    Ok(())
                },
            )?;
        }
        let streaming = ALLOCATOR.stats() - before;
        assert_eq!(streaming.allocations, 0);
        assert_eq!(streaming.reallocations, 0);
        assert_eq!(streaming.bytes_allocated, 0);
        assert!(count > 0 && checksum > 0);
    }
    Ok(())
}
