//! Regression loss selection under a reproducible training-label error.
//! Recalculate every score and latency percentile from the archived rows.
mod measure;

use super::{digest, fixtures, read_json, report::median, stats, trials::format_mib, valid_hash};
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

#[derive(clap::Args)]
pub struct Args {
    /// Verify the published predictions, raw timings and model selection offline.
    #[arg(long)]
    archive: bool,
    /// Also fit and time the official XGBoost 3.4.1 reference on the same matrices.
    #[arg(long, conflicts_with = "archive")]
    xgboost: Option<PathBuf>,
}

const GRID: &str = "examples/mpg/losses.yaml";
const FILE: &str = "native-robust.json";
const RAW: &str = "native-robust.jsonl.gz";
const CALLS: usize = 10_000;
const SEEDS: [u64; 3] = [42, 7, 123];
const DELTAS: [Option<f64>; 4] = [None, Some(0.25), Some(0.5), Some(1.)];
pub(super) const NAMES: [&str; 5] = ["MSE", "δ 0.25", "δ 0.5", "δ 1", "XGBoost"];
const SETS: [(&str, &str, usize, usize, usize); 2] = [
    ("mpg", "mpg", 280, 58, 17),
    ("abalone", "rings", 2_440, 453, 19),
];

#[derive(Serialize, Deserialize)]
struct Study {
    cli_sha256: String,
    response_sha256: String,
    grid_sha256: String,
    xgboost_3_4_1_sha256: Option<String>,
    samples_sha256: String,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Case {
    pub dataset: String,
    pub changed: usize,
    recipe_sha256: String,
    train_sha256: String,
    validation_sha256: String,
    matrix_sha256: [String; 2],
    pub mean: f64,
    pub std: f64,
    pub grid_wall_seconds: f64,
    pub grid_peak_bytes: Option<u64>,
    pub selected: usize,
    pub fits: Vec<Fit>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub method: String,
    pub seed: u64,
    pub epoch_or_round: usize,
    model_sha256: String,
    pub fit_seconds: f64,
    pub tree_fit_peak_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
    #[serde(flatten)]
    pub summary: Summary,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Summary {
    pub rmse: f64,
    pub mae: f64,
    pub r2: f64,
    pub latency_us: [f64; 3],
    pub rows_per_second: f64,
}

#[derive(Serialize, Deserialize)]
struct Raw {
    model_sha256: String,
    predictions: Vec<f64>,
    wall_ns: u64,
    ns: Vec<u64>,
}

impl Raw {
    fn summary(&mut self, labels: &[f32]) -> Result<Summary> {
        ensure!(self.ns.len() == CALLS, "wrong request count");
        let timing = stats::summarize(&mut self.ns, 1, self.wall_ns)?;
        let scores = fixtures::score(labels, &self.predictions, 0)?;
        let rmse = scores["rmse"].as_f64().context("RMSE")?;
        let n = labels.len() as f64;
        let mean = labels.iter().copied().map(f64::from).sum::<f64>() / n;
        let variance = labels
            .iter()
            .map(|&y| (f64::from(y) - mean).powi(2))
            .sum::<f64>()
            / n;
        ensure!(variance > 0., "expected nonconstant validation labels");
        Ok(Summary {
            rmse,
            mae: scores["mae"].as_f64().context("MAE")?,
            r2: 1. - rmse * rmse / variance,
            latency_us: ["p50_us", "p95_us", "p99_us"].map(|key| timing[key]),
            rows_per_second: timing["rows_per_second"],
        })
    }
}

// Keep the other fields as written, including missing horsepower. These
// datasets have integer or one-decimal-place targets.
fn alter(path: &Path, target: &str) -> Result<Vec<u8>> {
    let mut input = csv::Reader::from_path(path)?;
    let mut output = csv::Writer::from_writer(vec![]);
    let header = input.headers()?;
    output.write_record(header)?;
    let col = header
        .iter()
        .position(|k| k == target)
        .context("missing target")?;
    for (i, record) in input.records().enumerate() {
        let record = record?;
        if (i + 1) % 20 == 0 {
            let slip = 10. * record[col].parse::<f64>()?;
            ensure!(
                slip > 0. && slip.fract() == 0.,
                "expected integral changed label"
            );
            let value = format!("{slip:.0}");
            let mut row: Vec<_> = record.iter().collect();
            row[col] = &value;
            output.write_record(row)?;
        } else {
            output.write_record(&record)?;
        }
    }
    Ok(output.into_inner()?)
}

fn labels(bytes: &[u8], target: &str) -> Result<Vec<f32>> {
    let mut input = csv::Reader::from_reader(bytes);
    let col = input
        .headers()?
        .iter()
        .position(|k| k == target)
        .context("missing target")?;
    input.records().map(|r| Ok(r?[col].parse()?)).collect()
}

pub(super) fn average(fits: &[Fit], get: fn(&Fit) -> f64) -> f64 {
    fits.iter().map(get).sum::<f64>() / fits.len() as f64
}

pub(super) fn peak(fits: &[Fit]) -> Option<f64> {
    let mut values = fits
        .iter()
        .map(|f| f.peak_bytes.map(|b| b as f64 / 1_048_576.))
        .collect::<Option<Vec<_>>>()?;
    Some(median(&mut values))
}

pub(super) fn verify(dir: &Path, archived: bool) -> Result<Vec<Case>> {
    if archived {
        // The audited manifest also binds every model, both fitted matrices
        // per case, and the full response stream (predictions and timings).
        ensure!(
            digest(&dir.join(FILE))?
                == "e6a8828d11b35f4bb16be57e9d9556c041576a631214dcb4cfe71e91fdbf2793",
            "regression archive differs from the audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&dir.join(FILE))?)?;
    let trees = study.xgboost_3_4_1_sha256.as_deref();
    ensure!(
        valid_hash(&study.cli_sha256)
            && valid_hash(&study.response_sha256)
            && study.grid_sha256 == digest(Path::new(GRID))?
            && trees.is_none_or(valid_hash)
            && (!archived || trees.is_some())
            && study.samples_sha256 == digest(&dir.join(RAW))?
            && study.cases.len() == SETS.len() * 2,
        "invalid regression study"
    );
    let mut lines = BufReader::new(GzDecoder::new(fs::File::open(dir.join(RAW))?)).lines();
    for (i, c) in study.cases.iter().enumerate() {
        let (name, key, n, m, _) = SETS[i / 2];
        let base = Path::new("examples").join(name);
        let train = base.join("train.csv");
        let altered = i % 2 == 1;
        let source = if altered {
            alter(&train, key)?
        } else {
            fs::read(train)?
        };
        let validation = fs::read(base.join("validation.csv"))?;
        let y = labels(&source, key)?;
        let v = labels(&validation, key)?;
        let mean = y.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64;
        let var = y
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / n as f64;
        ensure!(
            c.dataset == name
                && c.changed == if altered { n / 20 } else { 0 }
                && c.recipe_sha256 == digest(&base.join("regression.yaml"))?
                && c.train_sha256 == crate::install::sha256(&source[..])?
                && c.validation_sha256 == crate::install::sha256(&validation[..])?
                && y.len() == n
                && v.len() == m
                && (mean - c.mean).abs() < 1e-10
                && (var.sqrt() - c.std).abs() < 1e-10
                && c.matrix_sha256.iter().all(|s| valid_hash(s))
                && (!altered || c.matrix_sha256 == study.cases[i - 1].matrix_sha256)
                && c.grid_wall_seconds > 0.
                && c.grid_peak_bytes != Some(0)
                && c.fits.len() == (DELTAS.len() + usize::from(trees.is_some())) * SEEDS.len(),
            "unexpected split, scale, matrix or measurement: {name}"
        );
        for (j, fit) in c.fits.iter().enumerate() {
            let mut raw: Raw =
                serde_json::from_str(&lines.next().context("missing response sample")??)?;
            let observed = raw.summary(&v)?;
            let saved = &fit.summary;
            ensure!(
                fit.method == NAMES[j / 3]
                    && fit.seed == SEEDS[j % 3]
                    && (1..=if j < 12 { 40 } else { 2000 }).contains(&fit.epoch_or_round)
                    && valid_hash(&fit.model_sha256)
                    && raw.model_sha256 == fit.model_sha256
                    && (saved.rmse - observed.rmse).abs() < 1e-10
                    && (saved.mae - observed.mae).abs() < 1e-10
                    && (saved.r2 - observed.r2).abs() < 1e-10
                    && saved.latency_us == observed.latency_us
                    && saved.rows_per_second == observed.rows_per_second
                    && fit.fit_seconds > 0.
                    && fit.tree_fit_peak_bytes != Some(0)
                    && (j >= 12 || fit.tree_fit_peak_bytes.is_none())
                    && fit.peak_bytes != Some(0),
                "inconsistent prediction or timing for {name}: {} / {}",
                fit.method,
                fit.seed
            );
        }
        let best = c.fits[..12]
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(|(j, rows)| (j, average(rows, |f| f.summary.rmse)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .context("empty grid")?;
        ensure!(c.selected == best.0, "wrong selection for {name}");
    }
    ensure!(lines.next().is_none(), "extra response samples");
    Ok(study.cases)
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        PathBuf::from("benchmarks/results")
    } else {
        measure::run(args.xgboost.as_deref())?
    };
    for c in verify(&dir, args.archive)? {
        println!(
            "\n{} · {} changed labels · 12-fit grid {:.2} s · peak {} MiB · selected {}",
            c.dataset,
            c.changed,
            c.grid_wall_seconds,
            format_mib(c.grid_peak_bytes.map(|n| n as f64 / 1_048_576.)),
            NAMES[c.selected]
        );
        for group in c.fits.as_chunks::<3>().0 {
            let mut p50 = group
                .iter()
                .map(|f| f.summary.latency_us[0])
                .collect::<Vec<_>>();
            println!(
                "{:8} · mean RMSE ↓ {:.4} · MAE ↓ {:.4} · R² ↑ {:.4} · median p50 ↓ {:.3} µs · peak ↓ {} MiB",
                group[0].method,
                average(group, |f| f.summary.rmse),
                average(group, |f| f.summary.mae),
                average(group, |f| f.summary.r2),
                median(&mut p50),
                format_mib(peak(group))
            );
        }
    }
    println!("Verified {}", dir.display());
    Ok(())
}
