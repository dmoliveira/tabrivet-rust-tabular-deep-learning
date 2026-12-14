//! Single-client inference timing. Use a release build and record hardware separately.
use anyhow::{Result, ensure};
use clap::Parser;
use serde_json::json;
use std::{hint::black_box, path::PathBuf, time::Instant};
use tabrivet::{Predictor, Row, device::Backend};

#[derive(Parser)]
struct Args {
    /// A single inference bundle.
    model: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[arg(long, default_value_t = 1000)]
    iterations: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (100..=100_000).contains(&args.iterations),
        "use 100 to 100000 iterations"
    );
    #[cfg(feature = "torch")]
    tch::set_num_threads(1);
    let device = args.device.resolve()?;
    let load = Instant::now();
    let net = Predictor::load(&args.model, device)?;
    let load_us = load.elapsed().as_secs_f64() * 1e6;
    // Fixed synthetic rows isolate model and transformation costs from CSV I/O.
    let numeric: Vec<Vec<_>> = (0..512)
        .map(|i| {
            net.profile()
                .columns
                .iter()
                .enumerate()
                .map(|(j, s)| {
                    let delta = ((i + j) % 5) as f64 * 0.25 - 0.5;
                    if (i + j) % 31 == 0 {
                        None
                    } else {
                        Some((s.mean + s.std * delta) as f32)
                    }
                })
                .collect()
        })
        .collect();
    let levels: Vec<Vec<_>> = net
        .profile()
        .vocabularies
        .iter()
        .map(|v| v.levels().collect())
        .collect();
    let categories: Vec<Vec<_>> = (0..512)
        .map(|i| {
            levels
                .iter()
                .map(|v| v.get(i % v.len().max(1)).copied())
                .collect()
        })
        .collect();
    let rows: Vec<_> = numeric
        .iter()
        .zip(&categories)
        .map(|(x, c)| Row::new(x, c))
        .collect();
    let first = Instant::now();
    black_box(net.predict_mixed(rows[0].numeric, rows[0].categorical)?);
    let first_us = first.elapsed().as_secs_f64() * 1e6;
    let mut results = Vec::new();
    for size in [1, 32, 512] {
        let score = || -> Result<()> {
            if size == 1 {
                black_box(net.predict_mixed(rows[0].numeric, rows[0].categorical)?);
            } else {
                black_box(net.predict_mixed_batch(&rows[..size])?);
            }
            Ok(())
        };
        for _ in 0..25 {
            score()?;
        }
        let mut timings = Vec::with_capacity(args.iterations);
        let wall = Instant::now();
        for _ in 0..args.iterations {
            let start = Instant::now();
            score()?;
            timings.push(start.elapsed().as_secs_f64() * 1e6);
        }
        let seconds = wall.elapsed().as_secs_f64();
        timings.sort_unstable_by(f64::total_cmp);
        let quantile = |p: usize| timings[(p * args.iterations).div_ceil(100) - 1];
        results.push(json!({
            "batch_size": size, "seconds":seconds,
            "p50_us": quantile(50), "p95_us":quantile(95), "p99_us":quantile(99),
            "rows_per_second": (size * args.iterations) as f64 / seconds,
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "device":device, "threads":1,"features":net.profile().columns.len()+levels.len(),
            "model": net.profile().model, "task":net.profile().schema.task,
            "process_memory":tabrivet::ProcessMemory::capture(),
            "warmup_calls":25, "timed_calls":args.iterations,
            "load_us":load_us, "first_prediction_us":first_us,"results":results
        }))?
    );
    Ok(())
}
