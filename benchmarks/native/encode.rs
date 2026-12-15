//! Isolate model loading and in-memory text encoding. Use `text predict`
//! in a separate process for the streaming CSV workflow and its peak RAM.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};
use tabrivet::{ProcessMemory, matrix::CsrMatrix, text::Predictor};

#[derive(Parser)]
struct Args {
    model: PathBuf,
    input: PathBuf,
    text: String,
}

// Independently reproduce the byte stream of topics::write_matrix so that
// older study digests cover every column, value and row boundary.
fn fingerprint(x: &CsrMatrix) -> Result<String> {
    let (rows, columns) = x.shape();
    let mut hash = Sha256::new();
    hash.update((rows as u64).to_le_bytes());
    hash.update((columns as u64).to_le_bytes());
    for i in 0..rows {
        let row = x.row(i)?;
        hash.update((row.len() as u64).to_le_bytes());
        for &(column, value) in row {
            hash.update(column.to_le_bytes());
            hash.update(value.to_le_bytes());
        }
    }
    Ok(hex::encode(hash.finalize()))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let model = Predictor::load(&args.model)?;
    let load_seconds = start.elapsed().as_secs_f64();

    ensure!(args.input.metadata()?.len() <= 16 << 20, "input too large");
    let mut reader = csv::Reader::from_path(&args.input)?;
    let column = reader
        .headers()?
        .iter()
        .position(|name| name == args.text)
        .context("missing text column")?;
    let texts = reader
        .records()
        .map(|r| Ok(r?[column].to_owned()))
        .collect::<csv::Result<Vec<_>>>()?;

    let start = Instant::now();
    let x = model.vocabulary().transform(&texts, 32 << 20)?;
    let encode_seconds = start.elapsed().as_secs_f64();
    let csr_sha256 = fingerprint(&x)?;
    println!(
        "{}",
        json!({
            "load_seconds": load_seconds, "encode_seconds": encode_seconds,
            "matrix": x.summary(), "csr_sha256": csr_sha256,
            "peak_rss_bytes": ProcessMemory::capture().peak_rss_bytes,
        })
    );
    Ok(())
}
