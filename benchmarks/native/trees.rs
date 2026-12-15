//! Optional third-party reference worker. The XGBoost shared library is
//! opened only in this process, never by the TabRivet CLI or library.
mod news_data;
mod news_trees;
mod worker;
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use news_data::Task::{News, Sentiment};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use xgb::{Booster, DMatrix};

#[derive(Parser)]
struct Args {
    library: PathBuf,
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    Version,
    NewsFit {
        data: PathBuf,
        dir: PathBuf,
        seed: u64,
    },
    NewsPredict {
        data: PathBuf,
        dir: PathBuf,
        split: String,
    },
    SentimentFit {
        data: PathBuf,
        dir: PathBuf,
        seed: u64,
    },
    SentimentPredict {
        data: PathBuf,
        dir: PathBuf,
        split: String,
    },
    Fit {
        dir: PathBuf,
        features: usize,
        classes: usize,
        seed: u64,
    },
    Time(worker::Args),
}

fn floats(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    let (floats, rest) = bytes.as_chunks::<4>();
    ensure!(
        rest.is_empty() && !floats.is_empty(),
        "invalid binary input"
    );
    Ok(floats.iter().map(|&v| f32::from_le_bytes(v)).collect())
}

fn matrix(dir: &Path, split: &str, features: usize) -> Result<DMatrix> {
    let name = if split == "validation" {
        "input"
    } else {
        split
    };
    let data = floats(&dir.join(format!("{name}.f32")))?;
    let labels = floats(&dir.join(format!("{split}.labels")))?;
    ensure!(
        labels.len().checked_mul(features) == Some(data.len()),
        "invalid row width"
    );
    let mut m = DMatrix::from_dense(&data, labels.len())?;
    m.set_labels(&labels)?;
    Ok(m)
}

// Convert raw reference outputs to the same owned schema returned by TabRivet.
fn predictions(raw: Vec<f32>, rows: usize, classes: usize) -> Result<Vec<f64>> {
    let width = if classes > 2 { classes } else { 1 };
    ensure!(raw.len() == rows * width, "unexpected XGBoost output shape");
    let mut out = Vec::with_capacity(rows * (classes + 1));
    for row in raw.chunks_exact(width) {
        let p = f64::from(row[0]);
        match classes {
            0 => out.push(p),
            2 => out.extend([f64::from(p > 0.5), 1. - p, p]),
            _ => {
                let best = (1..classes).fold(0, |a, b| if row[b] > row[a] { b } else { a });
                out.push(best as f64);
                out.extend(row.iter().copied().map(f64::from));
            }
        }
    }
    Ok(out)
}

fn fit(dir: &Path, features: usize, classes: usize, seed: u64) -> Result<()> {
    let train = matrix(dir, "train", features)?;
    let validation = matrix(dir, "validation", features)?;
    let (objective, metric) = match classes {
        0 => ("reg:squarederror", "rmse"),
        2 => ("binary:logistic", "logloss"),
        3..=256 => ("multi:softprob", "mlogloss"),
        _ => anyhow::bail!("unsupported class count"),
    };
    let mut booster = Booster::new_with_cached_dmats(&Default::default(), &[&train, &validation])?;
    for (key, value) in [
        ("booster", "gbtree"),
        ("device", "cpu"),
        ("tree_method", "hist"),
        ("objective", objective),
        ("eval_metric", metric),
        ("boost_from_average", "1"),
        ("nthread", "1"),
        ("eta", "0.05"),
        ("seed", &seed.to_string()),
    ] {
        booster.set_param(key, value)?;
    }
    if classes > 2 {
        booster.set_param("num_class", &classes.to_string())?;
    }
    let (mut best, mut selected) = (f32::INFINITY, 0);
    for i in 0..2000 {
        booster.update(&train, i)?;
        let scores = booster.evaluate(&validation)?;
        let score = *scores.get(metric).context("missing validation metric")?;
        ensure!(score.is_finite(), "invalid validation score");
        if score < best {
            best = score;
            selected = i + 1;
        }
        if i + 1 - selected == 50 {
            break;
        }
    }
    let mut model = booster.slice(0, selected)?;
    model.set_param("nthread", "1")?;
    model.save(dir.join("trees.ubj"))?;
    // Match the Rust trainer's boundary: after saving, before reference predictions.
    let peak = proc_memstat::snapshot().peak_rss.filter(|&n| n > 0);
    let mut reply = json!({"rounds":selected, "fit_peak_rss_bytes":peak});
    reply["validation"] = json!(predictions(
        model.predict(&validation)?,
        validation.num_rows(),
        classes
    )?);
    if dir.join("test.labels").is_file() {
        let test = matrix(dir, "test", features)?;
        reply["test"] = json!(predictions(
            model.predict(&test)?,
            test.num_rows(),
            classes
        )?);
    }
    println!("{reply}");
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    xgb::load_library(args.library).map_err(anyhow::Error::msg)?;
    match args.action {
        Action::NewsFit { data, dir, seed } => news_trees::fit(News, &data, &dir, seed),
        Action::NewsPredict { data, dir, split } => news_trees::predict(News, &data, &dir, &split),
        Action::SentimentFit { data, dir, seed } => news_trees::fit(Sentiment, &data, &dir, seed),
        Action::SentimentPredict { data, dir, split } => {
            news_trees::predict(Sentiment, &data, &dir, &split)
        }
        Action::Version => {
            // A newly serialized model records the loaded runtime version,
            // independently of the Rust binding and any frozen input files.
            let mut model = Booster::new(&Default::default())?;
            model.set_param("num_feature", "1")?;
            let info: serde_json::Value = serde_json::from_slice(&model.save_buffer(false)?)?;
            println!("{}", info["version"]);
            Ok(())
        }
        Action::Fit {
            dir,
            features,
            classes,
            seed,
        } => fit(&dir, features, classes, seed),
        Action::Time(args) => {
            let input = args.input()?;
            let start = Instant::now();
            let mut model = Booster::load(&args.model)?;
            model.set_param("nthread", "1")?;
            model.set_param("device", "cpu")?;
            let load = start.elapsed();
            // Construct a fresh DMatrix per call: reusing it can cache predictions.
            let score = |i: usize| {
                let features = &input[i * args.features..(i + args.batch) * args.features];
                let batch = DMatrix::from_dense(features, args.batch)?;
                predictions(model.predict(&batch)?, args.batch, args.classes)
            };
            args.measure(load, score, |values, take, output| {
                output.extend_from_slice(&values[..take * (1 + args.classes)]);
                Ok(())
            })
        }
    }
}
