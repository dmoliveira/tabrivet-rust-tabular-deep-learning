//! One call evaluates an entire already-scored cohort, including drop.
mod call_clock;
#[path = "prefix_reports/input.rs"]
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
    ensure!(args.calls == 200, "expected 200 complete reports");
    let start = Instant::now();
    let request = args.input.load()?;
    let load_ns = ns(start);
    let start = Instant::now();
    let first = request.evaluate()?;
    let scores = first.consume();
    let build_ns = ns(start);
    let output = request.output(&first)?;
    let start = Instant::now();
    drop(first);
    let first_ns = build_ns + ns(start);
    let mut total = 0;
    let mut timing = measure(&[()], args.calls, args.histogram, |_| {
        total += request.evaluate()?.consume();
        Ok(())
    })?;
    ensure!(
        total == args.calls as u64 * scores,
        "incomplete report loop"
    );
    timing["load_ns"] = load_ns.into();
    timing["first_ns"] = first_ns.into();
    timing["output"] = output;
    println!("{timing}");
    Ok(())
}
