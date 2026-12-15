//! Optional third-party reference worker. The XGBoost shared library is
//! opened only in this process, never by the TabRivet CLI or library.
mod news_data;
mod news_trees;
mod rank_trees;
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
    RankFit {
        dir: PathBuf,
        features: usize,
        seed: u64,
        model: PathBuf,
    },
    RankPredict {
        model: PathBuf,
        input: PathBuf,
        features: usize,
        output: PathBuf,
    },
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
        /// Save the selected prefix here and defer all prediction exports.
        #[arg(long)]
        save_only: Option<PathBuf>,
        /// One little-endian float32 per training row. Never applied to validation.
        #[arg(long, requires = "save_only")]
        weights: Option<PathBuf>,
    },
    /// Score a prepared matrix in a fresh process. Use zero classes for regression.
    Predict {
        model: PathBuf,
        input: PathBuf,
        features: usize,
        classes: usize,
        output: PathBuf,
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

fn best_class(row: &[f32]) -> usize {
    (1..row.len()).fold(0, |a, b| if row[b] > row[a] { b } else { a })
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
                out.push(best_class(row) as f64);
                out.extend(row.iter().copied().map(f64::from));
            }
        }
    }
    Ok(out)
}

fn fit(
    dir: &Path,
    features: usize,
    classes: usize,
    seed: u64,
    save_only: Option<&Path>,
    weights: Option<&Path>,
) -> Result<()> {
    let mut train = matrix(dir, "train", features)?;
    if let Some(path) = weights {
        let w = floats(path)?;
        ensure!(
            w.len() == train.num_rows()
                && w.iter().all(|v| v.is_finite() && *v >= 0.)
                && w.iter().any(|v| *v > 0.),
            "invalid DMatrix weights"
        );
        train.set_weights(&w)?;
        ensure!(train.get_weights()? == w, "DMatrix weight mismatch");
    }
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
    let mut history = Vec::new();
    for i in 0..2000 {
        booster.update(&train, i)?;
        let scores = booster.evaluate(&validation)?;
        let score = *scores.get(metric).context("missing validation metric")?;
        ensure!(score.is_finite(), "invalid validation score");
        history.push(f64::from(score));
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
    if let Some(path) = save_only {
        ensure!(!path.try_exists()?, "model already exists");
        model.save(path)?;
        println!(
            "{}",
            json!({"selected":selected, "validation_loss":history,
                "peak_rss_bytes":proc_memstat::snapshot().peak_rss.filter(|&n| n > 0)})
        );
        return Ok(());
    }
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

fn predict(
    model: &Path,
    input: &Path,
    features: usize,
    classes: usize,
    output: &Path,
) -> Result<()> {
    ensure!(features > 0 && matches!(classes, 0 | 2..=256));
    let mut model = Booster::load(model)?;
    model.set_param("device", "cpu")?;
    model.set_param("nthread", "1")?;
    let x = floats(input)?;
    ensure!(x.len().is_multiple_of(features));
    let rows = x.len() / features;
    let matrix = DMatrix::from_dense(&x, rows)?;
    drop(x);
    let scores = model.predict(&matrix)?;
    let width = if classes > 2 { classes } else { 1 };
    ensure!(scores.len() == rows * width, "unexpected prediction shape");
    let mut out = csv::Writer::from_writer(fs::File::create_new(output)?);
    out.write_record(
        std::iter::once("prediction".to_owned())
            .chain((0..classes).map(|i| format!("probability_{i}"))),
    )?;
    let mut p = Vec::with_capacity(classes);
    for row in scores.chunks_exact(width) {
        if classes == 0 {
            out.serialize((f64::from(row[0]),))?;
            continue;
        }
        if classes == 2 {
            let p = f64::from(row[0]);
            out.serialize((u8::from(p > 0.5), 1. - p, p))?;
            continue;
        }
        p.clear();
        p.extend(row.iter().copied().map(f64::from));
        out.serialize((best_class(row), &p))?;
    }
    out.flush()?;
    println!(
        "{}",
        json!({"rows":rows, "peak_rss_bytes":proc_memstat::snapshot().peak_rss.filter(|&n| n > 0)})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    xgb::load_library(args.library).map_err(anyhow::Error::msg)?;
    match args.action {
        Action::RankFit {
            dir,
            features,
            seed,
            model,
        } => rank_trees::fit(&dir, features, seed, &model),
        Action::RankPredict {
            model,
            input,
            features,
            output,
        } => rank_trees::predict(&model, &input, features, &output),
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
            save_only,
            weights,
        } => fit(
            &dir,
            features,
            classes,
            seed,
            save_only.as_deref(),
            weights.as_deref(),
        ),
        Action::Predict {
            model,
            input,
            features,
            classes,
            output,
        } => predict(&model, &input, features, classes, &output),
        Action::Time(args) if args.groups.is_some() => rank_trees::time(args),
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
