//! Count one complete lookup through drop in a separate calibrated process.
mod allocations;
#[path = "selected_history/input.rs"]
mod input;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use serde_json::json;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: input::Input,
}

fn main() -> Result<()> {
    let request = Args::parse().input.load()?;
    let first = request.lookup()?;
    let cells = first.cells();
    controls(first.counts.csr_parts().1)?;
    let output = request.verify(&first)?;
    drop(first);
    let before = ALLOCATOR.stats();
    let count = request.lookup()?.cells();
    let diff = ALLOCATOR.stats() - before;
    ensure!(count == cells, "incomplete allocation probe");
    ensure!(
        diff.allocations == diff.deallocations && diff.bytes_allocated == diff.bytes_deallocated,
        "unbalanced lookup allocations"
    );
    println!("{}", json!({"output":output, "events":events(diff)}));
    Ok(())
}
