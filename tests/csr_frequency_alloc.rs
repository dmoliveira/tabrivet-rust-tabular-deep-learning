use anyhow::Result;
use stats_alloc::{INSTRUMENTED_SYSTEM, StatsAlloc};
use std::alloc::System;
use tabrivet::{features::CsrFrequencyFilter, matrix::CsrMatrix};

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn fitting_a_very_wide_sparse_matrix_does_not_allocate_by_width() -> Result<()> {
    let width = i32::MAX as usize;
    let train = CsrMatrix::from_csr_parts(
        width,
        vec![0, 1, 2],
        vec![(0, 1.), ((width - 1) as u32, 1.)],
    )?;
    let budget = CsrFrequencyFilter::fit_bytes(2, 1)?;
    let before = ALLOCATOR.stats();
    let filter = CsrFrequencyFilter::fit(&train, 1, 1, budget)?;
    let allocated = ALLOCATOR.stats() - before;
    assert_eq!(filter.input_columns(), width);
    assert_eq!(filter.columns().collect::<Vec<_>>(), [(0, 1)]);
    assert!(allocated.bytes_allocated < 1024, "{allocated:?}");
    Ok(())
}
