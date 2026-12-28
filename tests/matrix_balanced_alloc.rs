#![cfg(feature = "train")]

use anyhow::Result;
use stats_alloc::{INSTRUMENTED_SYSTEM, StatsAlloc};
use std::{alloc::System, hint::black_box};
use tabrivet::matrix::{
    CsrMatrix,
    classifier::{Architecture, Config},
};

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn validation_rows_do_not_allocate_a_prediction_matrix() -> Result<()> {
    let train = CsrMatrix::from_sorted_rows(1, [vec![], vec![], vec![]])?;
    let labels = [0, 1, 2];
    let make = |n: usize| -> Result<_> {
        let x = CsrMatrix::from_sorted_rows(1, (0..n).map(|_| Vec::new()))?;
        let y = (0..n).map(|i| i % 3).collect::<Vec<_>>();
        Ok((x, y))
    };
    let (small, small_y) = make(6)?;
    let (large, large_y) = make(60_000)?;
    let mut cfg = Config::new(Architecture::Logistic, 3);
    cfg.epochs = 2;
    let select = cfg.with_balanced_accuracy();
    let budget = select.fit_bytes(3, 1)?;
    drop(select.fit((&train, &labels), (&small, &small_y), budget)?);

    let measure = |x: &CsrMatrix, y: &[usize]| -> Result<_> {
        let before = ALLOCATOR.stats();
        let fit = select.fit((&train, &labels), (x, y), budget)?;
        let allocated = (ALLOCATOR.stats() - before).bytes_allocated;
        black_box(&fit);
        Ok((allocated, fit.validation_balanced_accuracy))
    };
    let (small_bytes, small_scores) = measure(&small, &small_y)?;
    let (large_bytes, large_scores) = measure(&large, &large_y)?;
    assert_eq!(small_scores, large_scores);
    assert!(
        large_bytes <= small_bytes + 4096,
        "small validation allocated {small_bytes} bytes, large allocated {large_bytes}"
    );
    Ok(())
}
