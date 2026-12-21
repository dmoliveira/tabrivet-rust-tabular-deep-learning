//! MovieLens 100K explicit ratings. Only fit and validation supply labels.
use anyhow::{Result, ensure};
use clap::Parser;
use serde_json::json;
use std::{
    fs::{self, File},
    hint::black_box,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use tabrivet::ranking::ratings::{Config, Model, Rating};

#[path = "ratings/cold.rs"]
mod cold;

const SHAPE: (usize, usize) = (943, 1622);
const BUDGET: usize = 2 << 20;

#[derive(Parser)]
struct Args {
    #[arg(value_parser = ["fit", "score", "serve", "serve-tags"])]
    action: String,
    data: PathBuf,
    run: PathBuf,
    factors: usize,
    seed: u64,
    /// Genre experiment: held-out block 0..4, or 5 for the original split.
    #[arg(long)]
    cold_block: Option<usize>,
}

fn pair<const N: usize>(row: &[u8; N]) -> (u32, u32) {
    let id = |offset: usize| u32::from_le_bytes(row[offset..offset + 4].try_into().unwrap());
    (id(0), id(4))
}

fn ratings(path: &Path, count: usize) -> Result<Vec<Rating>> {
    let bytes = fs::read(path)?;
    let (rows, tail) = bytes.as_chunks::<16>();
    ensure!(tail.is_empty() && rows.len() == count, "rating count");
    Ok(rows
        .iter()
        .map(|row| {
            let (user, item) = pair(row);
            Rating {
                user,
                item,
                value: f64::from_le_bytes(row[8..].try_into().unwrap()),
            }
        })
        .collect())
}

fn fit(args: &Args, path: &Path) -> Result<()> {
    let train = ratings(&args.data.join("fit.bin"), 68_000)?;
    let valid = ratings(&args.data.join("valid.bin"), 12_000)?;
    let config = Config::new(args.factors, args.seed);
    let start = Instant::now();
    let fit = config.fit(SHAPE, &train, &valid, BUDGET)?;
    let solver = start.elapsed().as_secs_f64();
    let mut file = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer(&mut file, &fit.model.parameters())?;
    file.flush()?;
    println!(
        "{}",
        json!({
            "curve":fit.validation_rmse, "selected":fit.best_epoch, "solver_s":solver,
            "workspace":config.fit_bytes(SHAPE, train.len())?, "peak":proc_memstat::snapshot().peak_rss,
            "seed":config.seed, "factors":config.factors, "rate":config.learning_rate,
            "decay":config.decay, "penalty":config.regularization
        })
    );
    Ok(())
}

fn serve<T: Copy>(
    pairs: &[T],
    predict: impl Fn(T) -> Result<f64>,
    load_ns: u128,
    out: &mut impl Write,
) -> Result<()> {
    ensure!(pairs.len() == 64);
    let start = Instant::now();
    let first = predict(pairs[0])?;
    let first_ns = start.elapsed().as_nanos();
    out.write_all(&first.to_le_bytes())?;
    let mut single = Vec::with_capacity(512);
    let mut batch = Vec::with_capacity(128);
    let mut expected = [0.; 64];
    for (v, &p) in expected.iter_mut().zip(pairs) {
        *v = predict(black_box(p))?;
    }
    ensure!(first.to_bits() == expected[0].to_bits());
    for i in 0..512 {
        let p = pairs[i % 64];
        let start = Instant::now();
        let value = predict(black_box(p))?;
        single.push(start.elapsed().as_nanos());
        ensure!(value.to_bits() == expected[i % 64].to_bits());
    }
    let mut values = [0.; 64];
    let fill = |scores: &mut [f64]| -> Result<()> {
        for (score, &p) in scores.iter_mut().zip(black_box(pairs)) {
            *score = predict(p)?;
        }
        Ok(())
    };
    for _ in 0..64 {
        fill(&mut values)?;
        black_box(&values);
    }
    for j in 0..128 {
        let start = Instant::now();
        fill(&mut values)?;
        batch.push(start.elapsed().as_nanos());
        ensure!(
            values
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        if j == 0 || j == 127 {
            for value in values {
                out.write_all(&value.to_le_bytes())?;
            }
        }
    }
    println!(
        "{}",
        json!({"first_ns":first_ns, "load_ns":load_ns, "single":single, "batch":batch,
               "peak":proc_memstat::snapshot().peak_rss})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(matches!(args.factors, 0 | 24) && matches!(args.seed, 42 | 7 | 123));
    if let Some(block) = args.cold_block {
        return cold::run(&args, block);
    }
    ensure!(args.action != "serve-tags", "expected --cold-block");
    let path = args.run.join("model.json");
    if args.action == "fit" {
        return fit(&args, &path);
    }
    let start = Instant::now();
    let (mean, factors, users, items): (f64, usize, Vec<f64>, Vec<f64>) =
        serde_json::from_slice(&fs::read(path)?)?;
    ensure!(factors == args.factors);
    ensure!(users.len() == SHAPE.0 * (1 + factors) && items.len() == SHAPE.1 * (1 + factors));
    let model = Model::from_parameters(mean, factors, users, items)?;
    let load_ns = start.elapsed().as_nanos();
    let bytes = fs::read(args.data.join("queries.bin"))?;
    let (queries, tail) = bytes.as_chunks::<8>();
    ensure!(tail.is_empty() && queries.len() == 32_000, "query count");
    let mut out = BufWriter::new(File::create_new(
        args.run.join(format!("{}.bin", args.action)),
    )?);
    if args.action == "serve" {
        let probe: Vec<_> = queries[12_000..12_064].iter().map(pair).collect();
        serve(&probe, |(u, i)| model.predict(u, i), load_ns, &mut out)?;
    } else {
        for row in queries {
            let (user, item) = pair(row);
            out.write_all(&model.predict(user, item)?.to_le_bytes())?;
        }
        println!("{}", json!({"rows":32_000}));
    }
    out.flush()?;
    Ok(())
}
