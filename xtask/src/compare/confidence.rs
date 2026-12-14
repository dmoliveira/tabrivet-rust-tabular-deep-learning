//! Fit one scalar on an independent split. The same classifier, examples
//! and class order must be used on both sides of each comparison.
mod artifacts;
pub(super) mod diagrams;
pub(super) mod lesson;
mod measure;

use super::{digest, report::median};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    path::{Path, PathBuf},
};

#[derive(clap::Args)]
pub struct Args {
    /// Include a previous release CLI. With --diagrams it must support --temperature.
    #[arg(long, conflicts_with_all = ["archive", "from_run"])]
    previous: Option<PathBuf>,
    /// Check the published calibration and reliability sessions offline.
    #[arg(long, conflicts_with = "from_run")]
    archive: bool,
    /// Check a saved runs/confidence.* folder.
    #[arg(long)]
    from_run: Option<PathBuf>,
    /// Measure detailed reports with and without SVG output using a saved confidence run.
    #[arg(long, value_name = "RUN", conflicts_with_all = ["archive", "from_run"])]
    diagrams: Option<PathBuf>,
    /// Compare the batched Confidence lesson with a full-ranking notebooks executable.
    #[arg(long, value_name = "NOTEBOOKS", conflicts_with_all = ["archive", "from_run", "previous", "diagrams"])]
    lesson_control: Option<PathBuf>,
}

const SEEDS: [u64; 3] = [42, 7, 123];
const REPLAYS: [usize; 2] = [32, 128];
const TASKS: [(&str, usize, [usize; 4], usize); 2] = [
    ("banknote", 2, [829, 151, 189, 203], 512),
    ("letters", 26, [12_136, 1_891, 2_963, 3_010], 32),
];
const FILES: [&str; 5] = [
    "classifier.yaml",
    "train.csv",
    "validation.csv",
    "calibration.csv",
    "test.csv",
];
const METHODS: [&str; 3] = ["original", "scaled", "previous"];
const ARCHIVE: &str = "native-confidence.json";
const REPEAT: &str = "native-confidence-repeat.json";

// Six rounds: every ordering once with a historical control, AB/BA
// three times without one. Complete a pair or triple before changing size.
fn orders(previous: bool) -> impl Iterator<Item = (usize, [usize; 3])> {
    [
        [0, 1, 2],
        [1, 0, 2],
        [2, 0, 1],
        [0, 2, 1],
        [1, 2, 0],
        [2, 1, 0],
    ]
    .into_iter()
    .enumerate()
    .map(move |(round, order)| {
        let methods = if previous {
            order
        } else if round % 2 == 0 {
            [0, 1, 2]
        } else {
            [1, 0, 2]
        };
        (round, methods)
    })
}

fn schedule(previous: bool) -> impl Iterator<Item = (usize, usize, &'static str)> {
    orders(previous).flat_map(move |(round, methods)| {
        let batches = if round % 2 == 0 { [1, 32] } else { [32, 1] };
        batches.into_iter().flat_map(move |batch| {
            methods
                .into_iter()
                .take(if previous { 3 } else { 2 })
                .map(move |m| (round + 1, batch, METHODS[m]))
        })
    })
}

#[derive(Serialize, Deserialize)]
pub(super) struct Study {
    pub worker_sha256: String,
    pub previous_sha256: Option<String>,
    pub datasets: Vec<Dataset>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Dataset {
    pub name: String,
    inputs: [String; 5],
    pub models: Vec<Model>,
    pub replays: Vec<Calibration>,
    trials: Vec<Trial>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Model {
    pub seed: u64,
    epoch: usize,
    pub content_sha256: String,
    pub calibration: Calibration,
    pub original: Report,
    pub scaled: Report,
    /// All class probabilities in ID order for the illustrated test letter.
    pub example: Option<Vec<f64>>,
}

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Report {
    pub accuracy: f64,
    pub log_loss: f64,
    pub brier_score: f64,
    pub expected_calibration_error: f64,
    pub confidence_bins: Vec<Band>,
    pub hits: Vec<usize>,
    ranked_csv_sha256: String,
}

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Band {
    lower: f64,
    upper: f64,
    rows: usize,
    mean_confidence: f64,
    accuracy: f64,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Calibration {
    pub temperature: f64,
    pub rows: usize,
    pub log_loss_before: f64,
    pub log_loss_after: f64,
    evaluations: usize,
    pub spill_bytes: usize,
    sidecar_sha256: String,
    pub samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Sample {
    pub elapsed_seconds: f64,
    pub wall_seconds: f64,
    pub peak_rss_bytes: Option<u64>,
    pub peak_at_exit_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    round: usize,
    method: String,
    temperature: f64,
    batch_size: usize,
    passes: usize,
    rows: usize,
    batches: usize,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    rows_per_second: f64,
    sample: Sample,
}

pub(super) struct Timing {
    pub method: &'static str,
    pub batch: usize,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub rate: f64,
    pub wall: f64,
    pub peak_mib: Option<f64>,
}

fn valid_hash(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| c.is_ascii_hexdigit())
}

fn inputs(path: &Path) -> Result<[String; 5]> {
    let [a, b, c, d, e] = FILES.map(|name| digest(&path.join(name)));
    Ok([a?, b?, c?, d?, e?])
}

impl Sample {
    fn check(&self) -> Result<()> {
        ensure!(
            self.elapsed_seconds > 0.
                && self.wall_seconds >= self.elapsed_seconds
                && self.peak_rss_bytes != Some(0)
                && self.peak_at_exit_bytes != Some(0)
                && self
                    .peak_at_exit_bytes
                    .zip(self.peak_rss_bytes)
                    .is_none_or(|(a, b)| a >= b),
            "invalid time or peak memory"
        );
        Ok(())
    }
}

// Compare like counters across all processes, or leave the number unavailable.
pub(super) fn peak(samples: &[&Sample]) -> Option<f64> {
    let exit = samples.iter().all(|t| t.peak_at_exit_bytes.is_some());
    let mut peaks = samples
        .iter()
        .map(|s| {
            let bytes = if exit {
                s.peak_at_exit_bytes
            } else {
                s.peak_rss_bytes
            };
            bytes.map(|x| x as f64 / 1_048_576.)
        })
        .collect::<Option<Vec<_>>>()?;
    Some(median(&mut peaks))
}

impl Calibration {
    // Repeat fits should be identical except for the process measurements.
    fn same_fit(&self, other: &Self) -> bool {
        self.sidecar_sha256 == other.sidecar_sha256
            && self.temperature == other.temperature
            && self.log_loss_before == other.log_loss_before
            && self.log_loss_after == other.log_loss_after
            && self.evaluations == other.evaluations
            && self.spill_bytes == other.spill_bytes
            && self.rows == other.rows
    }

    fn check(&self, rows: usize, classes: usize, samples: usize) -> Result<()> {
        let bytes = rows * if classes == 2 { 5 } else { 1 + 4 * classes };
        ensure!(
            self.rows == rows
                && self.samples.len() == samples
                && (0.25..=4.).contains(&self.temperature)
                && (0.0..=self.log_loss_before).contains(&self.log_loss_after)
                && (1..=50).contains(&self.evaluations)
                && valid_hash(&self.sidecar_sha256)
                && self.spill_bytes == if bytes > 8 << 20 { bytes } else { 0 },
            "invalid temperature fit for {rows} calibration rows"
        );
        for sample in &self.samples {
            sample.check()?;
        }
        Ok(())
    }
}

impl Report {
    fn check(&self, rows: usize, classes: usize) -> Result<()> {
        ensure!(
            self.hits.len() == classes
                && self.hits[classes - 1] == rows
                && self.hits.windows(2).all(|p| p[0] <= p[1])
                && self.accuracy == self.hits[0] as f64 / rows as f64
                && self.log_loss >= 0.
                && (0.0..=if classes == 2 { 1. } else { 2. }).contains(&self.brier_score)
                && valid_hash(&self.ranked_csv_sha256),
            "invalid held-out metrics"
        );
        let (mut total, mut correct, mut error, mut edge) = (0, 0., 0., 0.);
        for b in &self.confidence_bins {
            let hits = b.accuracy * b.rows as f64;
            let bin = (b.lower * 10.).round();
            ensure!(
                (1..=rows).contains(&b.rows)
                    && b.lower >= edge
                    && b.upper <= 1.
                    && b.lower == bin / 10.
                    && b.upper == (bin + 1.) / 10.
                    && (b.lower..=b.upper).contains(&b.mean_confidence)
                    && (0.0..=1.).contains(&b.accuracy)
                    && (hits.round() - hits).abs() < 1e-9,
                "invalid confidence band"
            );
            total += b.rows;
            correct += hits.round();
            error += (b.accuracy - b.mean_confidence).abs() * b.rows as f64;
            edge = b.upper;
        }
        ensure!(
            total == rows
                && correct == self.hits[0] as f64
                && (error / rows as f64 - self.expected_calibration_error).abs() < 1e-12,
            "confidence bands disagree with accuracy or calibration error"
        );
        Ok(())
    }
}

impl Study {
    pub(super) fn published(dir: &Path) -> Result<[Self; 2]> {
        let first = Self::read(&dir.join(ARCHIVE))?;
        let repeat = Self::read(&dir.join(REPEAT))?;
        ensure!(
            first.worker_sha256 == repeat.worker_sha256
                && first.previous_sha256.is_some()
                && repeat.previous_sha256.is_none(),
            "expected the same CLI, with and without a control"
        );
        // Both studies have already been checked against the same split hashes,
        // dataset order, seeds, replay lengths and measurement schedules.
        for (a, b) in first.datasets.iter().zip(&repeat.datasets) {
            for (m, n) in a.models.iter().zip(&b.models) {
                ensure!(
                    m.content_sha256 == n.content_sha256
                        && m.epoch == n.epoch
                        && m.calibration.same_fit(&n.calibration)
                        && m.original == n.original
                        && m.scaled == n.scaled
                        && m.example == n.example,
                    "repeat changed {} seed {}",
                    a.name,
                    m.seed
                );
            }
            for (x, y) in a.replays.iter().zip(&b.replays) {
                ensure!(
                    x.same_fit(y),
                    "replayed calibration changed between sessions"
                );
            }
        }
        Ok([first, repeat])
    }

    fn read(path: &Path) -> Result<Self> {
        let study: Self = serde_json::from_reader(File::open(path)?)?;
        let previous = study.previous_sha256.is_some();
        ensure!(
            valid_hash(&study.worker_sha256)
                && study.previous_sha256.as_deref().is_none_or(valid_hash)
                && study.datasets.len() == TASKS.len(),
            "incomplete confidence study"
        );
        for (data, (name, classes, [_, _, cal, test], passes)) in study.datasets.iter().zip(TASKS) {
            ensure!(
                data.name == name
                    && data.models.len() == SEEDS.len()
                    && inputs(&Path::new("examples").join(name))? == data.inputs,
                "changed {name} inputs"
            );
            for (m, seed) in data.models.iter().zip(SEEDS) {
                ensure!(
                    m.seed == seed
                        && m.epoch > 0
                        && valid_hash(&m.content_sha256)
                        && m.original.hits == m.scaled.hits,
                    "invalid model or changed ranks"
                );
                m.calibration
                    .check(cal, classes, if seed == SEEDS[0] { 6 } else { 1 })?;
                m.original.check(test, classes)?;
                m.scaled.check(test, classes)?;
                ensure!(
                    m.example.is_some() == (name == "letters" && seed == SEEDS[0]),
                    "missing or unexpected letter example"
                );
                if let Some(p) = &m.example {
                    ensure!(
                        p.len() == classes
                            && p.iter().all(|x| (0.0..=1.).contains(x))
                            && (p.iter().sum::<f64>() - 1.).abs() < 1e-12,
                        "invalid example"
                    );
                }
            }
            let repeats = if name == "letters" { &REPLAYS[..] } else { &[] };
            ensure!(data.replays.len() == repeats.len(), "missing replay fits");
            let base = &data.models[0].calibration;
            for (fit, &times) in data.replays.iter().zip(repeats) {
                fit.check(cal * times, classes, 3)?;
                ensure!(
                    (fit.temperature - base.temperature).abs() < 1e-4
                        && (fit.log_loss_before - base.log_loss_before).abs() < 1e-10
                        && (fit.log_loss_after - base.log_loss_after).abs() < 1e-10,
                    "replayed fit changed"
                );
            }
            ensure!(
                data.trials.len() == schedule(previous).count(),
                "missing inference trials"
            );
            for (t, (round, batch, method)) in data.trials.iter().zip(schedule(previous)) {
                t.sample.check()?;
                ensure!(
                    (t.round, t.batch_size, t.method.as_str()) == (round, batch, method)
                        && t.temperature
                            == if method == "scaled" {
                                base.temperature
                            } else {
                                1.
                            }
                        && t.passes == passes
                        && t.rows == passes * test
                        && t.batches == passes * test.div_ceil(batch)
                        && t.p50_us >= 0.
                        && t.p50_us <= t.p95_us
                        && t.p95_us <= t.p99_us
                        && (t.rows_per_second * t.sample.elapsed_seconds - t.rows as f64).abs()
                            < 1e-6,
                    "bad {name} × {batch} {method} round {round}"
                );
            }
        }
        Ok(study)
    }
}

impl Dataset {
    pub(super) fn timings(&self) -> Vec<Timing> {
        let mut result = Vec::new();
        for batch in [1, 32] {
            for method in METHODS {
                let trials = self
                    .trials
                    .iter()
                    .filter(|t| t.method == method && t.batch_size == batch)
                    .collect::<Vec<_>>();
                if trials.is_empty() {
                    continue;
                }
                let mid = |get: fn(&Trial) -> f64| {
                    median(&mut trials.iter().map(|t| get(t)).collect::<Vec<_>>())
                };
                result.push(Timing {
                    method,
                    batch,
                    p50: mid(|t| t.p50_us),
                    p95: mid(|t| t.p95_us),
                    p99: mid(|t| t.p99_us),
                    rate: mid(|t| t.rows_per_second),
                    wall: mid(|t| t.sample.wall_seconds),
                    peak_mib: peak(&trials.iter().map(|t| &t.sample).collect::<Vec<_>>()),
                });
            }
        }
        result
    }
}

pub fn run(args: Args) -> Result<()> {
    if args.archive {
        let dir = Path::new("benchmarks/results");
        let [first, repeat] = Study::published(dir)?;
        let diagrams = diagrams::published(dir, &first)?;
        let lessons = lesson::published(dir, &first.datasets[1].models[0])?;
        println!("Session 1 · with previous CLI");
        print_study(&first, true);
        println!("Session 2 · identical models and scores · without previous CLI");
        print_study(&repeat, false);
        println!("Detailed evaluation · reliability diagrams\n{diagrams}");
        println!(
            "Confidence lesson · all ranks vs batches of 256\n{}",
            lessons.table
        );
        println!("Verified {ARCHIVE}, {REPEAT}, both diagram and both lesson studies");
        return Ok(());
    }
    let bin = crate::build("tabrivet", true)?;
    if let Some(previous) = args.lesson_control {
        return lesson::measure(&previous, &bin);
    }
    if let Some(root) = args.diagrams {
        return diagrams::measure(&root, &bin, args.previous.as_deref());
    }
    let path = match args.from_run {
        Some(dir) => dir.join("study.json"),
        None => measure::study(&bin, args.previous.as_deref())?,
    };
    let study = Study::read(&path).with_context(|| path.display().to_string())?;
    study.verify(path.parent().context("missing run directory")?, &bin)?;
    print_study(&study, true);
    println!("Verified {}", path.display());
    Ok(())
}

fn print_study(study: &Study, quality: bool) {
    let ram = |v: Option<f64>| v.map_or("unavailable".into(), |x| format!("{x:.2} MiB"));
    for data in &study.datasets {
        if quality {
            println!(
                "{} · test log loss ↓ · Brier ↓ · calibration error ↓ · accuracy ↑",
                data.name
            );
            for m in &data.models {
                let (a, b) = (&m.original, &m.scaled);
                println!(
                    "Seed {:3} · T {:.4} · {:.5e} → {:.5e} · {:.5e} → {:.5e} · {:.5e} → {:.5e} · {:.2}%",
                    m.seed,
                    m.calibration.temperature,
                    a.log_loss,
                    b.log_loss,
                    a.brier_score,
                    b.brier_score,
                    a.expected_calibration_error,
                    b.expected_calibration_error,
                    a.accuracy * 100.
                );
            }
        } else {
            println!("{}", data.name);
        }
        for c in std::iter::once(&data.models[0].calibration).chain(&data.replays) {
            let mid = median(
                &mut c
                    .samples
                    .iter()
                    .map(|s| s.elapsed_seconds * 1000.)
                    .collect::<Vec<_>>(),
            );
            println!(
                "Fit · {} rows · {mid:.3} ms · {} peak · {} spill bytes",
                c.rows,
                ram(peak(&c.samples.iter().collect::<Vec<_>>())),
                c.spill_bytes
            );
        }
        println!(
            "Seed 42 · medians of six processes · p50/p95/p99 µs ↓ · rows/s ↑ · peak RAM and wall time ↓"
        );
        for t in data.timings() {
            println!(
                "{:>8} × {:>2} · {:.3} / {:.3} / {:.3} · {:.0}/s · {} · {:.3} s",
                t.method,
                t.batch,
                t.p50,
                t.p95,
                t.p99,
                t.rate,
                ram(t.peak_mib),
                t.wall
            );
        }
    }
}
