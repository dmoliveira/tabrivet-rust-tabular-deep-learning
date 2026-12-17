//! Standalone calibration and one verified CSR pass. Never linked into the timer.
mod allocations;
#[path = "csr_cosine/inputs.rs"]
mod inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use inputs::{BUDGET, K, record, with_inputs};
use serde_json::json;
use std::{hint::black_box, path::PathBuf};
use tabrivet::IndexPrecision;

#[derive(Parser)]
struct Args {
    data: PathBuf,
    #[arg(value_enum)]
    precision: IndexPrecision,
}

fn main() -> Result<()> {
    let args = Args::parse();
    with_inputs(
        &args.data,
        args.precision,
        |requests, products, profiles| {
            let index = requests.sparse_index(products)?;
            let mut session = index.session(K, BUDGET)?;
            let mut ids = Vec::with_capacity(requests.case.active);
            let output = requests.verify(|i, hash| {
                requests.eligible(i, &mut ids)?;
                Ok(record(hash, session.search_within(profiles.row(i)?, &ids)?))
            })?;
            controls(&ids)?;
            let mut results = 0;
            let before = ALLOCATOR.stats();
            for i in 0..requests.case.shoppers {
                requests.eligible(i, &mut ids)?;
                results += black_box(session.search_within(profiles.row(i)?, &ids)?).len();
            }
            let after = ALLOCATOR.stats();
            ensure!(results == requests.case.results, "incomplete probe pass");
            println!(
                "{}",
                json!({
                    "output":output,"calls":requests.case.shoppers,
                    "session_bytes":session.buffer_bytes(),"events":events(after-before)
                })
            );
            ensure!(before == after, "allocation during repeated search");
            Ok(())
        },
    )
}
