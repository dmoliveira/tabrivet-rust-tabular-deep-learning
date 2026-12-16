//! Count lexical construction separately from timing and persistence.
mod allocations;

use allocations::{ALLOCATOR, controls, events};
use anyhow::Result;
use clap::Parser;
use serde_json::json;
use std::path::PathBuf;
use tabrivet::text::{SearchIndex, SearchMethod};

#[derive(Parser)]
struct Args {
    catalog: PathBuf,
    #[arg(value_parser = ["tfidf", "bm25"])]
    method: String,
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let method = if args.method == "tfidf" {
        SearchMethod::Tfidf
    } else {
        SearchMethod::default()
    };
    controls(&[&args.catalog, &args.output])?;
    let before = ALLOCATOR.stats();
    let index = SearchIndex::from_csv(&args.catalog, "title", method, 64 << 20)?;
    let stats = ALLOCATOR.stats() - before;
    let info = index.save(&args.output)?;
    println!("{}", json!({"events":events(stats), "index":info}));
    Ok(())
}
