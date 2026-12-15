//! Compare the same public API across CPU builds. No allocator instrumentation.
mod call_clock;
mod row_inputs;

use anyhow::Result;
use call_clock::ns;
use clap::Parser;
use row_inputs::Input;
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
    let model = args.input.load()?;
    let load_ns = ns(start);
    let requests = args.input.requests(&model)?;
    let start = Instant::now();
    requests[0].consume(&model)?;
    let first_ns = ns(start);
    let output = args.input.verify(&model, &requests)?;
    let mut result = call_clock::measure(&requests, args.passes, args.histogram, |x| {
        x.consume(&model)
    })?;
    result["load_ns"] = load_ns.into();
    result["first_ns"] = first_ns.into();
    result["output"] = json!(output);
    result["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    println!("{result}");
    Ok(())
}
