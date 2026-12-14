//! Measure just the retail history and validation split, without fitting a model.
#[path = "retail/checksum.rs"]
mod checksum;
mod retail;

use anyhow::Result;
use clap::Parser;
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{ProcessMemory, baskets::PurchaseLog, features::Tfidf};

#[derive(Parser)]
struct Args {
    /// Retail directory with catalog.csv and events.csv.
    #[arg(default_value = "examples/retail")]
    data: PathBuf,
    /// Also fill the dense product-pair cache inside the timer.
    #[arg(long)]
    with_pairs: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text, events)?;
    let start = Instant::now();
    let (past, labels) = log.window(243..304)?;
    if args.with_pairs {
        past.co_purchase_cosines()?;
    }
    let seconds = start.elapsed().as_secs_f64();

    // Check shopper alignment as well as every product ID, count and label.
    let digest = checksum::digest(past.history(), Some((past.shoppers(), &labels)))?;
    let memory = ProcessMemory::capture();
    let report = json!({
        "history": past.history().summary(), "labels": labels.summary(),
        "sha256": digest, "with_pairs": args.with_pairs,
        "window_seconds": seconds, "peak_rss_bytes": memory.peak_rss_bytes,
        "peak_rss_mib": memory.peak_rss_mib,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
