//! Train: `cargo tabrivet tune examples/msnbc/next.yaml --grid examples/ensemble.yaml --run runs/newsstand`
//! Replay: `cargo run --locked --release --no-default-features --example class_groups -- runs/newsstand/trial-001 csr 37053`
#[path = "msnbc/batches.rs"]
mod batches;
#[path = "msnbc/newsstand.rs"]
mod newsstand;

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use std::path::PathBuf;

#[derive(Clone, Copy, ValueEnum)]
enum Input {
    Dense,
    Csr,
}

/// Retain one list per distinct history and check every reader's next click.
#[derive(Parser)]
struct Args {
    /// Path to trial-001 with the three resident models.
    trial: PathBuf,
    #[arg(value_enum, default_value = "csr")]
    input: Input,
    /// Rows per batch. Defaults to the whole validation file.
    #[arg(default_value_t = 37_053, value_parser = clap::value_parser!(u16).range(1..=37_053))]
    batch: u16,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (models, file) = newsstand::open(&args.trial)?;
    let encoder = &models.resident_members().context("need resident models")?[0];
    let (mut readers, mut scored, mut hits, mut calls) = (0, 0, 0, 0);
    batches::for_each(file, args.batch.into(), |lines, rows| {
        // ANCHOR: group
        let budget = 16 << 20; // Both index arrays and the selected matrix.
        let lists = match args.input {
            Input::Csr => {
                let x = encoder.transform_sparse(rows, 4 << 20)?;
                x.map_unique_rows(budget, |batch| models.top_classes_sparse(batch, 3))?
            }
            Input::Dense => {
                let x = encoder.transform_batch(rows)?;
                x.map_unique_rows(budget, |batch| models.top_classes_transformed(batch, 3))?
            }
        };
        scored += lists.unique().len();
        for (i, guesses) in lists.iter().enumerate() {
            let actual = lines[i][9].parse::<usize>()?;
            ensure!(actual < 17, "unknown section");
            hits += usize::from(guesses.iter().any(|s| s.class == actual));
        }
        // ANCHOR_END: group
        if calls == 0 && rows.len() >= 25 {
            // Reader numbers start at one; SDK indices start at zero.
            let a = lists.get(13).context("missing reader 14")?;
            let b = lists.get(24).context("missing reader 25")?;
            println!("Readers 14 and 25 share storage: {}", std::ptr::eq(a, b));
            println!("Next sections: {} and {}", &lines[13][9], &lines[24][9]);
        }
        readers += rows.len();
        calls += 1;
        Ok(())
    })?;
    ensure!(readers > 0, "empty validation file");
    println!("{readers} readers · calls: {calls} · {scored} histories scored");
    println!("Top 3 ↑ {hits}/{readers}");
    Ok(())
}
