//! Time complete queries. No allocator instrumentation in this worker.
mod call_clock;
mod rank_inputs;

use anyhow::{Result, ensure};
use call_clock::ns;
use clap::{Parser, ValueEnum};
use rank_inputs::{Batch, Input, Query, Reader, fingerprint};
use serde_json::{Value, json};
use std::{hint::black_box, time::Instant};
use tabrivet::{Backend, Predictor, ProcessMemory};

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Batch,
    Session,
}

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: Input,
    mode: Mode,
    passes: usize,
    #[arg(long)]
    histogram: bool,
}

fn consume(index: usize, score: f64) {
    black_box((index, score));
}

fn measure(reader: &mut impl Reader, queries: &[Query<'_>], args: &Args) -> Result<Value> {
    ensure!((1..=512).contains(&args.passes));
    let start = Instant::now();
    reader.visit(&queries[0], consume)?;
    let first_ns = ns(start);
    let top_sha256 = fingerprint(reader, queries, 10)?;
    let mut result = call_clock::measure(queries, args.passes, args.histogram, |query| {
        reader.visit(query, consume)
    })?;
    result["first_ns"] = first_ns.into();
    result["output"] = json!({"top_sha256": top_sha256});
    Ok(result)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let path = args.input.model();
    let start = Instant::now();
    let model = Predictor::load(&path, Backend::Cpu)?;
    let load_ns = ns(start);
    let mut result = args.input.with_queries(&model, |queries| match args.mode {
        Mode::Batch => measure(&mut Batch(&model, 10), queries, &args),
        Mode::Session => {
            let start = Instant::now();
            let mut session = model.rank_session(10)?;
            let setup_ns = ns(start);
            let mut result = measure(&mut session, queries, &args)?;
            result["setup_ns"] = setup_ns.into();
            result["buffer_bytes"] = session.buffer_bytes().into();
            Ok(result)
        }
    })?;
    result["load_ns"] = load_ns.into();
    result["output"]["content_sha256"] = model.content_sha256().into();
    result["output"]["format"] = args.input.format().into();
    result["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    println!("{result}");
    Ok(())
}
