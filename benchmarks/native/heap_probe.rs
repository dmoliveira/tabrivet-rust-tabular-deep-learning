//! Stop with only the result live. Verification between counters may allocate.
use super::allocations::{ALLOCATOR, events};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::hint::black_box;

pub fn probe<T>(
    name: &str,
    minimum: usize,
    build: impl FnOnce() -> Result<T>,
    verify: impl FnOnce(&T) -> Result<Value>,
) -> Result<Value> {
    let before = ALLOCATOR.stats();
    let output = black_box(build()?);
    let built = ALLOCATOR.stats() - before;
    let answers = verify(&output)?;
    let before_drop = ALLOCATOR.stats();
    drop(black_box(output));
    let released = ALLOCATOR.stats() - before_drop;
    ensure!(
        released.allocations == 0
            && released.reallocations == 0
            && built.allocations == built.deallocations + released.deallocations
            && built.bytes_allocated == built.bytes_deallocated + released.bytes_deallocated
            && released.bytes_deallocated >= minimum,
        "unbalanced {name} construction"
    );
    Ok(json!({
        "method":name,"build":events(built),"drop":events(released),
        "retained_bytes":released.bytes_deallocated,"answers":answers
    }))
}
