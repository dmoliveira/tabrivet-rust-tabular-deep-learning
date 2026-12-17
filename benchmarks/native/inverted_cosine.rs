//! Matched row and feature layouts, both with ready-made CSR profiles.
mod call_clock;
#[path = "csr_cosine/clock.rs"]
mod clock;
#[path = "inverted_cosine/index.rs"]
mod index;
#[path = "csr_cosine/inputs.rs"]
mod inputs;

use anyhow::Result;
use call_clock::ns;
use clap::Parser;
use index::{Index, Mode};
use inputs::{K, with_inputs};
use std::{path::PathBuf, time::Instant};
use tabrivet::IndexPrecision;

#[derive(Parser)]
struct Args {
    data: PathBuf,
    #[arg(value_enum)]
    precision: IndexPrecision,
    #[arg(value_enum)]
    mode: Mode,
    passes: usize,
    #[arg(long)]
    histogram: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    with_inputs(
        &args.data,
        args.precision,
        |requests, products, profiles| {
            let run = clock::Run {
                requests,
                passes: args.passes,
                histogram: args.histogram,
                load_ns: ns(started),
                start: Instant::now(),
                include_active: false,
            };
            let index = Index::new(run.requests.sparse_index(products)?, args.mode)?;
            run.sparse(index.storage_bytes(), &profiles, index.session(K)?)
        },
    )
}
