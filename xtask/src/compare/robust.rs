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
    /// Repeat each loss grid with median/IQR scaling, sharing the tree reference.
    #[arg(long)]
    scaling: bool,
    /// Compare both scales at the same cutoffs in rings or mpg, instead of fitted units.
    #[arg(long, conflicts_with = "scaling")]
    cutoffs: bool,
}

const CALLS: usize = 10_000;
const SEEDS: [u64; 3] = [42, 7, 123];
pub(super) const NAMES: [&str; 5] = ["MSE", "δ 0.25", "δ 0.5", "δ 1", "XGBoost"];
struct LossGrid {
    path: &'static str,
    field: &'static str,
    thresholds: [Option<f64>; 4],
    names: [&'static str; 5],
}

const SCALED: LossGrid = LossGrid {
    path: "examples/mpg/losses.yaml",
    field: "huber_delta",
    thresholds: [None, Some(0.25), Some(0.5), Some(1.)],
    names: NAMES,
};
const ORIGINAL_UNITS: LossGrid = LossGrid {
    path: "examples/abalone/cutoffs.yaml",
    field: "huber_cutoff",
    thresholds: [None, Some(0.5), Some(1.), Some(2.)],
    names: ["MSE", "cutoff 0.5", "cutoff 1", "cutoff 2", "XGBoost"],
};
const SETS: [(&str, &str, usize, usize, usize); 2] = [
    ("mpg", "mpg", 280, 58, 17),
    ("abalone", "rings", 2_440, 453, 19),
];

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Scale {
    #[default]
    Standard,
    Robust,
}

impl Scale {
    fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Robust => "robust",
        }
    }

    fn recipe(self, base: &Path) -> Result<String> {
        let source = fs::read_to_string(base.join("regression.yaml"))?;
        Ok(match self {
            Self::Standard => source,
            Self::Robust => {
                ensure!(
                    source.matches("schema:\n").count() == 1,
                    "unexpected schema"
                );
                source.replace("schema:\n", "schema:\n  target_scaling: robust\n")
            }
        })
    }
}

pub(super) struct Protocol {
    grid: &'static LossGrid,
    prefix: &'static str,
    file: &'static str,
    raw: &'static str,
    audited: &'static str,
    scales: &'static [Scale],
}

pub(super) const LOSSES: Protocol = Protocol {
    grid: &SCALED,
    prefix: "robust.",
    file: "native-robust.json",
    raw: "native-robust.jsonl.gz",
    audited: "e6a8828d11b35f4bb16be57e9d9556c041576a631214dcb4cfe71e91fdbf2793",
    scales: &[Scale::Standard],
};
pub(super) const SCALING: Protocol = Protocol {
    grid: &SCALED,
    prefix: "scaling.",
    file: "native-scaling.json",
    raw: "native-scaling.jsonl.gz",
    audited: "01e60de76e73b8b9bd0c1b0da87647b4b4d14cde6e13e8636b45d0083fe6fcde",
    scales: &[Scale::Standard, Scale::Robust],
};
pub(super) const CUTOFFS: Protocol = Protocol {
    grid: &ORIGINAL_UNITS,
    prefix: "cutoffs.",
    file: "native-cutoffs.json",
    raw: "native-cutoffs.jsonl.gz",
    audited: "5b2feb0984301e3a44b4dcde527e86cbe06cc3b2f86a368e62a4deb6cb52d266",
    scales: &[Scale::Standard, Scale::Robust],
};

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
    #[serde(default)]
    target_scaling: Scale,
    #[serde(alias = "mean")]
    pub center: f64,
    #[serde(alias = "std")]
    pub divisor: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quartiles: Option<[f64; 3]>,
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

// Use an independent two-pass variance or full sort on these small fixtures.
fn verify_scale(c: &Case, mut y: Vec<f32>) -> Result<()> {
    let n = y.len() as f64;
    let (center, divisor, quartiles) = match c.target_scaling {
        Scale::Standard => {
            let mean = y.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
            let var = y
                .iter()
                .map(|&x| (f64::from(x) - mean).powi(2))
                .sum::<f64>()
                / n;
            (mean, var.sqrt(), None)
        }
        Scale::Robust => {
            y.sort_unstable_by(f32::total_cmp);
            let q = [0.25, 0.5, 0.75].map(|p| {
                let pos = (n - 1.) * p;
                let a = f64::from(y[pos.floor() as usize]);
                let b = f64::from(y[pos.ceil() as usize]);
                a + pos.fract() * (b - a)
            });
            (q[1], (q[2] - q[0]) / 1.3489795003921634, Some(q))
        }
    };
    ensure!(
        (center - c.center).abs() < 1e-10
            && (divisor - c.divisor).abs() < 1e-10
            && c.quartiles == quartiles,
        "wrong training transform: {} / {}",
        c.dataset,
        c.target_scaling.name()
    );
    Ok(())
}

pub(super) fn verify(dir: &Path, archived: bool, protocol: &Protocol) -> Result<Vec<Case>> {
    if archived {
        // The audited manifest also binds every model, both fitted matrices
        // per case, and the full response stream (predictions and timings).
        ensure!(
            digest(&dir.join(protocol.file))? == protocol.audited,
            "regression archive differs from the audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&dir.join(protocol.file))?)?;
    let trees = study.xgboost_3_4_1_sha256.as_deref();
    let scales = protocol.scales.len();
    ensure!(
        valid_hash(&study.cli_sha256)
            && valid_hash(&study.response_sha256)
            && study.grid_sha256 == digest(Path::new(protocol.grid.path))?
            && trees.is_none_or(valid_hash)
            && (!archived || trees.is_some())
            && study.samples_sha256 == digest(&dir.join(protocol.raw))?
            && study.cases.len() == SETS.len() * 2 * scales,
        "invalid regression study"
    );
    let mut lines = BufReader::new(GzDecoder::new(fs::File::open(dir.join(protocol.raw))?)).lines();
    for (i, c) in study.cases.iter().enumerate() {
        let (name, key, n, m, _) = SETS[i / scales / 2];
        let base = Path::new("examples").join(name);
        let train = base.join("train.csv");
        let altered = i / scales % 2 == 1;
        let mode = protocol.scales[i % scales];
        let with_trees = trees.is_some() && mode == Scale::Standard;
        let source = if altered {
            alter(&train, key)?
        } else {
            fs::read(train)?
        };
        let validation = fs::read(base.join("validation.csv"))?;
        let y = labels(&source, key)?;
        let v = labels(&validation, key)?;
        ensure!(
            c.dataset == name
                && c.changed == if altered { n / 20 } else { 0 }
                && c.target_scaling == mode
                && c.recipe_sha256 == crate::install::sha256(mode.recipe(&base)?.as_bytes())?
                && c.train_sha256 == crate::install::sha256(&source[..])?
                && c.validation_sha256 == crate::install::sha256(&validation[..])?
                && y.len() == n
                && v.len() == m
                && c.matrix_sha256.iter().all(|s| valid_hash(s))
                && c.matrix_sha256 == study.cases[i - i % (2 * scales)].matrix_sha256
                && c.grid_wall_seconds > 0.
                && c.grid_peak_bytes != Some(0)
                && c.fits.len()
                    == (protocol.grid.thresholds.len() + usize::from(with_trees)) * SEEDS.len(),
            "unexpected split, scale, matrix or measurement: {name}"
        );
        verify_scale(c, y)?;
        for (j, fit) in c.fits.iter().enumerate() {
            let mut raw: Raw =
                serde_json::from_str(&lines.next().context("missing response sample")??)?;
            let observed = raw.summary(&v)?;
            let saved = &fit.summary;
            ensure!(
                fit.method == protocol.grid.names[j / 3]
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

/// The explorer shows a single MSE and tree control across two separately
/// measured sessions. Require the same splits, encoding and control fits.
pub(super) fn matched_scales(dir: &Path) -> Result<[Vec<Case>; 2]> {
    let scaled = verify(dir, true, &SCALING)?;
    let fixed = verify(dir, true, &CUTOFFS)?;
    for (a, b) in scaled.iter().zip(&fixed) {
        ensure!(
            a.train_sha256 == b.train_sha256
                && a.validation_sha256 == b.validation_sha256
                && a.matrix_sha256 == b.matrix_sha256
                && a.center == b.center
                && a.divisor == b.divisor
                && a.quartiles == b.quartiles,
            "cutoff study changed inputs or scaling"
        );
        for (x, y) in a.fits.iter().zip(&b.fits) {
            if matches!(x.method.as_str(), "MSE" | "XGBoost") {
                ensure!(
                    x.model_sha256 == y.model_sha256
                        && x.epoch_or_round == y.epoch_or_round
                        && x.summary.rmse == y.summary.rmse
                        && x.summary.mae == y.summary.mae
                        && x.summary.r2 == y.summary.r2,
                    "cutoff study changed {} control",
                    x.method
                );
            }
        }
    }
    Ok([scaled, fixed])
}

pub fn run(args: Args) -> Result<()> {
    let protocol = if args.cutoffs {
        &CUTOFFS
    } else if args.scaling {
        &SCALING
    } else {
        &LOSSES
    };
    let dir = if args.archive {
        PathBuf::from("benchmarks/results")
    } else {
        measure::run(args.xgboost.as_deref(), protocol)?
    };
    for c in verify(&dir, args.archive, protocol)? {
        println!(
            "\n{} · {} changed labels · {} (center {:.4}, divisor {:.4}) · 12-fit grid {:.2} s · peak {} MiB · selected {}",
            c.dataset,
            c.changed,
            c.target_scaling.name(),
            c.center,
            c.divisor,
            c.grid_wall_seconds,
            format_mib(c.grid_peak_bytes.map(|n| n as f64 / 1_048_576.)),
            protocol.grid.names[c.selected]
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
