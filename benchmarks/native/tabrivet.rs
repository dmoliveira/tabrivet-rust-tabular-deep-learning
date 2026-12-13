//! Native worker for paired_latency.py. Keep timing boundaries in sync with xgboost.cc.
use anyhow::{Result, ensure};
use clap::Parser;
use serde::Serialize;
use std::{fs, hint::black_box, io, path::PathBuf, time::Instant};
use tabrivet::{Predictor, device::Backend, metrics::Prediction};

const ENGINE: &str = if cfg!(feature = "torch") {
    "torch"
} else {
    "rust"
};

#[derive(Parser)]
#[command(version = ENGINE)]
struct Args {
    model: PathBuf,
    input: PathBuf,
    features: usize,
    rows: usize,
    classes: usize,
    batch: usize,
    warmup: usize,
    calls: usize,
}

#[derive(Serialize)]
struct Report {
    load_ns: u64,
    first_ns: u64,
    wall_ns: u64,
    ns: Vec<u64>,
    predictions: Vec<f64>,
}

enum Reply {
    Single(Prediction),
    Batch(Vec<Prediction>),
}

impl Reply {
    fn rows(&self) -> &[Prediction] {
        match self {
            Self::Single(result) => std::slice::from_ref(result),
            Self::Batch(results) => results,
        }
    }
}

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn main() -> Result<()> {
    let args = Args::parse();
    let Args {
        features,
        rows,
        classes,
        batch,
        warmup,
        calls,
        ..
    } = args;
    ensure!(
        (1..=256).contains(&features)
            && (1..=100_000).contains(&rows)
            && matches!(classes, 0 | 2 | 3)
            && (1..=1024).contains(&batch)
            && warmup <= 10_000
            && (1..=1_000_000).contains(&calls),
        "invalid benchmark dimensions"
    );
    let bytes = fs::read(args.input)?;
    ensure!(bytes.len() == 4 * rows * features, "incorrect input size");
    // Duplicate only the tail needed for batches crossing the validation boundary.
    let input: Vec<_> = bytes
        .chunks_exact(4 * features)
        .cycle()
        .take(rows + batch - 1)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|v| Some(f32::from_le_bytes(*v)))
                .collect::<Vec<_>>()
        })
        .collect();
    #[cfg(feature = "torch")]
    tch::set_num_threads(1);
    let start = Instant::now();
    let model = Predictor::load(&args.model, Backend::Cpu)?;
    let load_ns = elapsed(start);
    ensure!(
        model.profile().columns.len() == features,
        "feature count mismatch"
    );
    let score = |i: usize| -> Result<Reply> {
        if batch == 1 {
            Ok(Reply::Single(model.predict(&input[i])?))
        } else {
            Ok(Reply::Batch(model.predict_batch(&input[i..i + batch])?))
        }
    };
    let start = Instant::now();
    let first = score(0)?;
    let first_ns = elapsed(start);
    drop(black_box(first));
    for i in 0..warmup {
        black_box(score(i * batch % rows)?);
    }
    let mut ns = Vec::with_capacity(calls);
    let wall = Instant::now();
    for i in 0..calls {
        let offset = i * batch % rows;
        let start = Instant::now();
        let reply = score(offset)?;
        ns.push(elapsed(start));
        black_box(reply);
    }
    let wall_ns = elapsed(wall);

    // Verify every validation row using the measured batch size, outside the clock.
    let mut predictions = Vec::with_capacity(rows * (classes + 1));
    for start in (0..rows).step_by(batch) {
        let reply = score(start)?;
        ensure!(reply.rows().len() == batch, "unexpected output rows");
        for row in reply.rows().iter().take(rows - start) {
            match row {
                Prediction::Ranking { .. } => anyhow::bail!("ranking requires a grouped benchmark"),
                Prediction::Regression { prediction } => {
                    ensure!(classes == 0, "expected classification");
                    predictions.push(*prediction);
                }
                Prediction::Classification {
                    prediction,
                    probabilities,
                } => {
                    ensure!(classes == probabilities.len(), "class count mismatch");
                    predictions.push(*prediction as f64);
                    predictions.extend(probabilities);
                }
            }
        }
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &Report {
            load_ns,
            first_ns,
            wall_ns,
            ns,
            predictions,
        },
    )?;
    Ok(())
}
