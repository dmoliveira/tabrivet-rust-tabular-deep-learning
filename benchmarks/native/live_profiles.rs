//! Time the complete request, including construction and release of intermediates.
mod call_clock;
#[path = "live_profiles/requests.rs"]
mod requests;

use anyhow::{Result, ensure};
use call_clock::{measure, ns};
use clap::Parser;
use requests::{Inputs, Mode};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{IndexPrecision, ProcessMemory};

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
    let start = Instant::now();
    let inputs = Inputs::load(&args.data, args.precision)?;
    ensure!(args.passes == inputs.case.passes, "wrong pass count");
    let load_ns = ns(start);
    let start = Instant::now();
    let mut session = inputs.session(args.mode)?;
    let setup_ns = ns(start);
    let bytes = session.buffer_bytes();
    let start = Instant::now();
    session.call(inputs.shoppers[0])?;
    let first_ns = ns(start);
    let output = session.verify()?;
    let mut results = 0;
    let mut timing = measure(&inputs.shoppers, args.passes, args.histogram, |&id| {
        results += session.call(id)?;
        Ok(())
    })?;
    ensure!(
        results == inputs.case.results * args.passes,
        "incomplete timed pass"
    );
    ensure!(bytes == session.buffer_bytes(), "workspace grew");
    timing["load_ns"] = load_ns.into();
    timing["setup_ns"] = setup_ns.into();
    timing["first_ns"] = first_ns.into();
    timing["buffer_bytes"] = bytes.into();
    timing["output"] = output;
    timing["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    println!("{timing}");
    Ok(())
}
