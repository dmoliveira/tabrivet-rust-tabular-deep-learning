//! Deterministic performance fixture. Its scores only describe this generated task.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
};

#[derive(Parser)]
struct Args {
    /// New destination for train.csv, validation.csv and config.toml.
    destination: PathBuf,
    #[arg(long, default_value_t = 1_000_000)]
    rows: u64,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=256))]
    threads: u32,
    #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..=1024))]
    width: u32,
}

fn write_csv(file: File, seed: u64, rows: u64) -> Result<()> {
    let mut out = BufWriter::with_capacity(256 * 1024, file);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    writeln!(out, "a,b,c,d,e,f,g,h,y")?;
    for _ in 0..rows {
        let [a, b, c, d, e, f, g, h] = std::array::from_fn(|_| rng.random_range(-100_i32..=100));
        let y = 2 * a - 3 * b + c * d / 20;
        write!(out, "{a},{b},{c},{d},{e},{f},{g},")?;
        if h % 10 != 0 {
            write!(out, "{h}")?;
        }
        writeln!(out, ",{y}")?;
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.rows > 0, "rows must be positive");
    let dir = args.destination;
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&dir).context("use a new destination directory")?;
    write_csv(File::create_new(dir.join("train.csv"))?, 43, args.rows)?;
    write_csv(File::create_new(dir.join("validation.csv"))?, 71, 8192)?;
    fs::write(
        dir.join("config.toml"),
        format!(
            r#"version = 1

[data]
train = "train.csv"
validation = "validation.csv"

[schema]
task = "regression"
target = "y"
features = ["a", "b", "c", "d", "e", "f", "g", "h"]

[model]
width = {}
blocks = 1

[training]
threads = {}
device = "cpu"
epochs = 1
batch_size = 2048
shuffle_batches = 8
checkpoint_steps = 1000
"#,
            args.width, args.threads
        ),
    )?;
    println!("Wrote {} training rows to {}", args.rows, dir.display());
    Ok(())
}
