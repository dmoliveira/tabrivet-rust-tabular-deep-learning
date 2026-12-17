//! Repeated requests from one resident purchase log, without an allocation counter.
mod call_clock;
#[path = "selected_history/input.rs"]
mod input;

use anyhow::{Result, ensure};
use call_clock::{measure, ns};
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: input::Input,
    calls: usize,
    #[arg(long)]
    histogram: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.calls == 256, "expected 256 requests");
    let start = Instant::now();
    let request = args.input.load()?;
    let load_ns = ns(start);
    let start = Instant::now();
    let first = request.lookup()?;
    let nonzero = first.cells();
    let lookup_ns = ns(start);
    // Pause for verification of this exact result, then time its drop.
    let output = request.verify(&first)?;
    let start = Instant::now();
    drop(first);
    let first_ns = lookup_ns + ns(start);
    let mut cells = 0;
    let mut timing = measure(&[()], args.calls, args.histogram, |_| {
        cells += request.lookup()?.cells();
        Ok(())
    })?;
    ensure!(cells == args.calls * nonzero, "incomplete timed lookup");
    timing["load_ns"] = load_ns.into();
    timing["first_ns"] = first_ns.into();
    timing["output"] = output;
    println!("{timing}");
    Ok(())
}
