//! One warmed CSV call with heap counters; use the ordinary CLI for timing.
mod allocations;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};
use tabrivet::Ensemble;

#[derive(Parser)]
struct Args {
    input: PathBuf,
    #[arg(long = "model", required = true)]
    models: Vec<PathBuf>,
    #[arg(long, default_value_t = 512)]
    batch_size: usize,
    #[arg(long)]
    stream: bool,
    /// Export probabilities to a temporary CSV instead of scoring labels.
    #[arg(long)]
    export: bool,
}

fn digest(path: &Path) -> Result<String> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut hash = Sha256::new();
    loop {
        let block = reader.fill_buf()?;
        if block.is_empty() {
            return Ok(hex::encode(hash.finalize()));
        }
        hash.update(block);
        let n = block.len();
        reader.consume(n);
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let models = if args.stream {
        Ensemble::stream(&args.models)?
    } else {
        Ensemble::load(&args.models)?
    };
    controls(&args.models)?;
    let (counts, result) = if args.export {
        let dir = tempfile::tempdir()?;
        let export = |path: &Path| models.predict_csv(&args.input, path, args.batch_size);
        let warm = dir.path().join("warm.csv");
        let path = dir.path().join("mean.csv");
        let expected = export(&warm)?;
        let start = ALLOCATOR.stats();
        let rows = export(&path)?;
        let counts = ALLOCATOR.stats() - start;
        let hash = digest(&path)?;
        ensure!(rows == expected && hash == digest(&warm)?, "changed export");
        (counts, json!({"rows":rows, "csv_sha256":hash}))
    } else {
        let evaluate = || models.evaluate(&args.input, args.batch_size);
        let expected = evaluate()?;
        let start = ALLOCATOR.stats();
        let metrics = evaluate()?;
        let counts = ALLOCATOR.stats() - start;
        ensure!(metrics == expected, "changed summary");
        (counts, json!({"rows":metrics.rows(), "metrics":metrics}))
    };
    ensure!(
        counts.allocations == counts.deallocations
            && counts.bytes_allocated == counts.bytes_deallocated,
        "unbalanced heap counters: {counts:?}"
    );
    let report = json!({
        "member_sha256":models.member_sha256(), "stream":args.stream,
        "batch_size":args.batch_size, "input_sha256":digest(&args.input)?,
        "events":events(counts), "result":result
    });
    println!("{report}");
    Ok(())
}
