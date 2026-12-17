//! Train: `cargo tabrivet tune examples/msnbc/next.yaml --grid examples/ensemble.yaml --run runs/newsstand`
//! Replay: `cargo run --locked --release --no-default-features --example class_batches -- runs/newsstand/trial-001 csr 512`
#[path = "msnbc/newsstand.rs"]
mod newsstand;

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use tabrivet::{ClassScore, Row};

#[derive(Clone, Copy, ValueEnum)]
enum Input {
    Rows,
    Dense,
    Csr,
}

/// Count correct suggestions while keeping at most one batch of readers.
#[derive(Parser)]
struct Args {
    /// Path to trial-001 with the three resident models.
    trial: PathBuf,
    #[arg(value_enum, default_value = "rows")]
    input: Input,
    /// Maximum number of validation visitors per call.
    #[arg(default_value_t = 512, value_parser = clap::value_parser!(u16).range(1..=512))]
    batch: u16,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (models, mut file) = newsstand::open(&args.trial)?;
    let encoder = &models.resident_members().context("need resident models")?[0];
    let mut session = models.class_session(3)?;
    let cap = usize::from(args.batch);
    let mut lines = vec![csv::StringRecord::new(); cap];
    let mut numbers = vec![[None; 4]; cap];
    let (mut readers, mut calls, mut last, mut largest) = (0, 0, 0, 0);
    let (mut hits, mut switches, mut switch_hits) = (0, 0, 0);
    loop {
        let mut n = 0;
        while n < cap && file.read_record(&mut lines[n])? {
            for (j, value) in numbers[n].iter_mut().enumerate() {
                *value = Some(lines[n][5 + j].parse::<f32>()?);
            }
            n += 1;
        }
        if n == 0 {
            break;
        }
        let pages: Vec<_> = lines[..n]
            .iter()
            .map(|line| [0, 1, 2, 3, 4].map(|i| Some(&line[i])))
            .collect();
        let rows: Vec<_> = (0..n).map(|i| Row::new(&numbers[i], &pages[i])).collect();
        // ANCHOR: visit
        let visit = |i: usize, guesses: &[ClassScore]| -> Result<()> {
            // Read the answer only after scoring. Row indices restart at each batch.
            let actual = lines[i][9].parse::<usize>()?;
            ensure!(actual < 17, "unknown section");
            let hit = usize::from(guesses.iter().any(|s| s.class == actual));
            hits += hit;
            if actual != lines[i][4].parse::<usize>()? {
                switches += 1;
                switch_hits += hit;
            }
            Ok(())
        };
        match args.input {
            Input::Rows => session.for_each(&rows, visit)?,
            Input::Dense => {
                let dense = encoder.transform_batch(&rows)?;
                largest = largest.max(size_of_val(dense.as_flat()));
                session.for_each_transformed(&dense, visit)?;
            }
            Input::Csr => {
                let csr = encoder.transform_sparse(&rows, 1 << 20)?;
                largest = largest.max(csr.summary().sparse_bytes);
                session.for_each_sparse(&csr, visit)?;
            }
        }
        // ANCHOR_END: visit
        readers += n;
        calls += 1;
        last = n;
    }
    ensure!(readers > 0, "empty validation file");
    println!("{readers} readers · {calls} calls · {last} in the last call");
    println!("Top 3 ↑ {hits}/{readers} · on switches ↑ {switch_hits}/{switches}");
    if largest > 0 {
        println!("Largest fitted batch ↓ {largest} logical bytes");
    }
    println!("Session buffers ↓ {} heap bytes", session.buffer_bytes());
    Ok(())
}
