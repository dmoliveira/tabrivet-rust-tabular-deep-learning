//! Separate throughput and latency processes; no instrumented allocator.
mod call_clock;
mod ensemble_inputs;

use anyhow::Result;
use call_clock::ns;
use clap::Parser;
use ensemble_inputs::Input;
use serde_json::json;
use std::time::Instant;
use tabrivet::ProcessMemory;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: Input,
    passes: usize,
    #[arg(long)]
    histogram: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let mean = args.input.load()?;
    let load_ns = ns(start);
    args.input.with_requests(&mean, |requests| {
        let start = Instant::now();
        requests[0].consume(&mean)?;
        let first_ns = ns(start);
        let output = args.input.verify(&mean, requests)?;
        let mut result =
            call_clock::measure(requests, args.passes, args.histogram, |x| x.consume(&mean))?;
        result["load_ns"] = load_ns.into();
        result["first_ns"] = first_ns.into();
        result["output"] = output;
        result["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
        println!("{result}");
        Ok(())
    })
}
