//! One calibrated live pass between two independent verification passes.
mod allocations;
#[path = "live_profiles/requests.rs"]
mod requests;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use requests::{Inputs, Mode};
use serde_json::json;
use stats_alloc::Stats;
use std::path::PathBuf;
use tabrivet::IndexPrecision;

#[derive(Parser)]
struct Args {
    data: PathBuf,
    #[arg(value_enum)]
    precision: IndexPrecision,
    #[arg(value_enum)]
    mode: Mode,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let inputs = Inputs::load(&args.data, args.precision)?;
    let mut session = inputs.session(args.mode)?;
    let bytes = session.buffer_bytes();
    controls(&inputs.shoppers)?;
    let output = session.verify()?;
    let mut results = 0;
    let before = ALLOCATOR.stats();
    for &id in &inputs.shoppers {
        results += session.call(id)?;
    }
    let diff = ALLOCATOR.stats() - before;
    ensure!(
        results == inputs.case.results,
        "incomplete allocation probe"
    );
    ensure!(
        session.verify()? == output && session.buffer_bytes() == bytes,
        "changed session"
    );
    match args.mode {
        Mode::Owned => ensure!(
            diff.allocations >= inputs.case.shoppers
                && diff.allocations == diff.deallocations
                && diff.bytes_allocated > 0
                && diff.bytes_allocated == diff.bytes_deallocated,
            "unbalanced owned control"
        ),
        Mode::Borrowed => ensure!(diff == Stats::default(), "borrowed request allocated"),
    }
    println!(
        "{}",
        json!({"output":output,"calls":inputs.case.shoppers,"buffer_bytes":bytes,"events":events(diff)})
    );
    Ok(())
}
