//! Isolate the public ranking accumulator on the frozen, unquoted
//! query,grade,score fixture. The CLI separately times streaming CSV.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    hint::black_box,
    path::PathBuf,
    time::{Duration, Instant},
};
use tabrivet::{ProcessMemory, RankingReport, RankingScores};

#[derive(Parser)]
struct Args {
    input: PathBuf,
    passes: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!((1..=8192).contains(&args.passes), "invalid pass count");
    let input = fs::read_to_string(args.input)?;
    let hash = hex::encode(Sha256::digest(input.as_bytes()));
    let mut lines = input.lines();
    ensure!(lines.next() == Some("query,grade,score"));
    let mut rows = Vec::new();
    for line in lines {
        let (id, rest) = line.split_once(',').context("missing grade")?;
        let (grade, score) = rest.split_once(',').context("missing score")?;
        rows.push((id, grade.parse::<u8>()?, score.parse::<f64>()?));
    }
    let mut elapsed = Duration::ZERO;
    let mut first = None;
    for _ in 0..args.passes {
        let start = Instant::now();
        let mut scores = RankingScores::new(RankingReport::DEFAULT_CUTOFFS)?;
        for &(id, grade, value) in black_box(rows.as_slice()) {
            scores.push(id, grade, value)?;
        }
        let result = black_box(scores.finish()?);
        elapsed += start.elapsed();
        if let Some(expected) = &first {
            ensure!(expected == &result, "report changed between passes");
        } else {
            first = Some(result);
        }
    }
    let mut out = serde_json::to_value(first.context("no passes")?)?;
    out["input_sha256"] = hash.into();
    out["scores_sha256"] = serde_json::Value::Null;
    out["passes"] = args.passes.into();
    out["elapsed_seconds"] = elapsed.as_secs_f64().into();
    let ram = ProcessMemory::capture();
    out["peak_rss_bytes"] = json!(ram.peak_rss_bytes);
    out["peak_rss_mib"] = json!(ram.peak_rss_mib);
    println!("{out}");
    Ok(())
}
