//! Generate the example files or measure a single projection in a fresh process.
#[path = "parquet_projection/fixture.rs"]
mod fixture;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{
    env,
    path::{Path, PathBuf},
    time::Instant,
};
use tabrivet::{ProcessMemory, data::parquet::Projection};

#[derive(Serialize)]
struct Measurement {
    columns: usize,
    rows: u64,
    bytes_fetched: u64,
    seconds: f64,
    rows_per_second: f64,
    peak_rss_bytes: Option<u64>,
    label_sum: u64,
}

fn scan(path: &Path) -> Result<Measurement> {
    let start = Instant::now();
    let mut reader = Projection::open(path)?;
    let mut rows = 0_u64;
    let mut label_sum = 0;
    while let Some(record) = reader.read()? {
        ensure!(record[0].parse::<u64>()? == rows, "wrong row ID");
        let label = record[3].parse::<u64>()?;
        ensure!(label == u64::from(rows % 5 < 2), "wrong label");
        label_sum += label;
        std::hint::black_box(record);
        rows += 1;
    }
    let seconds = start.elapsed().as_secs_f64();
    Ok(Measurement {
        columns: reader.columns().len(),
        rows,
        bytes_fetched: reader.bytes_fetched(),
        seconds,
        rows_per_second: rows as f64 / seconds,
        peak_rss_bytes: ProcessMemory::capture().peak_rss_bytes,
        label_sum,
    })
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let Some(action) = args.next() else {
        anyhow::bail!("expected generate DIR, study DIR or scan MANIFEST");
    };
    let path = PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("expected a path"))?,
    );
    ensure!(args.next().is_none());
    if action == "generate" || action == "study" {
        let size = if action == "generate" { 7 } else { 16_384 };
        return fixture::generate(&tabrivet::config::dataset_path(path)?, size);
    }
    ensure!(action == "scan", "expected generate, study or scan");
    println!("{}", serde_json::to_string(&scan(&path)?)?);
    Ok(())
}
