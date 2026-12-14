//! Compare whole Confidence lessons. Separate the fitting timer because the
//! two versions do the same training before evaluating or plotting anything.
use super::{Model, digest, median, orders, valid_hash};
use crate::compare::invoke;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fmt::Write, fs, path::Path, process::Command, time::Instant};

const FILE: &str = "notebooks-rank-batches.csv";
const VARIANTS: [&str; 2] = ["full", "batched"];
const BATCHES: [usize; 2] = [3010, 256];
const CHARTS: [usize; 2] = [3, 5];

#[derive(Serialize, Deserialize)]
struct Trial {
    round: usize,
    position: usize,
    variant: String,
    rank_batch: usize,
    charts: usize,
    elapsed_seconds: f64,
    wall_seconds: f64,
    peak_rss_bytes: Option<u64>,
    peak_rss_mib: Option<f64>,
    worker_sha256: String,
    content_sha256: String,
    comparison_sha256: String,
    fit_ms: f64,
}

fn schedule() -> impl Iterator<Item = (usize, usize, usize)> {
    orders(false).flat_map(|(round, order)| [(round + 1, 1, order[0]), (round + 1, 2, order[1])])
}

pub(super) fn measure(previous: &Path, cli: &Path) -> Result<()> {
    let current = crate::build("notebooks", true)?;
    let hashes = [digest(previous)?, digest(&current)?];
    ensure!(
        hashes[0] != hashes[1],
        "expected two different notebook builds"
    );
    let out = crate::output_dir("lesson-batches.")?;
    println!("Confidence trials: {}", out.display());
    let mut csv = csv::Writer::from_path(out.join(FILE))?;
    let mut diagrams = None;
    for (round, position, method) in schedule() {
        let variant = VARIANTS[method];
        let dir = out.join(format!("{round}-{variant}"));
        let bin = [previous, &current][method];
        let start = Instant::now();
        let run = Command::new(bin)
            .args(["confidence", "--output"])
            .arg(&dir)
            .output()?;
        let wall_seconds = start.elapsed().as_secs_f64();
        ensure!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let log = String::from_utf8(run.stdout)?;
        fs::write(dir.join("report.txt"), &log)?;
        let fit_ms = log
            .lines()
            .find_map(|s| s.strip_prefix("⏱ Train and select · ")?.strip_suffix(" ms"))
            .context("missing lesson training time")?
            .parse()?;
        let record: Value = serde_json::from_slice(&fs::read(dir.join("lesson.json"))?)?;
        ensure!(
            record["lesson"] == "confidence"
                && record["fits"] == 1
                && record["charts"] == CHARTS[method]
                && log.contains("Same order for all 26 letters on 3010 test rows")
                && log.contains("batch 256")
                && log.contains("seed 42"),
            "wrong notebook or incomplete rank check"
        );
        let model = invoke(
            Command::new(cli)
                .arg("inspect")
                .arg(dir.join("letters/best.safetensors")),
        )?;
        let reference = out.join("1-full");
        for file in [
            "comparison.csv",
            "temperature.json",
            "loss.svg",
            "band.svg",
            "letters.svg",
        ] {
            ensure!(
                digest(&dir.join(file))? == digest(&reference.join(file))?,
                "changed {file}"
            );
        }
        if method == 1 {
            let pair = [
                digest(&dir.join("before.svg"))?,
                digest(&dir.join("after.svg"))?,
            ];
            ensure!(
                diagrams.get_or_insert_with(|| pair.clone()) == &pair,
                "changed diagram"
            );
        }
        let trial = Trial {
            round,
            position,
            variant: variant.into(),
            rank_batch: BATCHES[method],
            charts: CHARTS[method],
            fit_ms,
            wall_seconds,
            elapsed_seconds: record["elapsed_seconds"].as_f64().context("lesson time")?,
            peak_rss_bytes: record["peak_rss_bytes"].as_u64(),
            peak_rss_mib: record["peak_rss_mib"].as_f64(),
            worker_sha256: hashes[method].clone(),
            content_sha256: model["content_sha256"]
                .as_str()
                .context("missing model digest")?
                .into(),
            comparison_sha256: digest(&dir.join("comparison.csv"))?,
        };
        println!(
            "{round} · {variant} · {:.3} s · {}",
            trial.elapsed_seconds,
            crate::ram_mib(&record["peak_rss_bytes"])
        );
        csv.serialize(trial)?;
    }
    csv.flush()?;
    ensure!(
        hashes == [digest(previous)?, digest(&current)?],
        "notebook changed during study"
    );
    read(&out.join(FILE))?;
    println!("Verified 12 fits, temperatures, reports and rank checks.");
    Ok(())
}

fn read(path: &Path) -> Result<Vec<Trial>> {
    let trials = csv::Reader::from_path(path)?
        .deserialize()
        .collect::<csv::Result<Vec<Trial>>>()?;
    ensure!(
        trials.len() == schedule().count(),
        "missing Confidence trials"
    );
    let first = &trials[0];
    ensure!(
        valid_hash(&first.content_sha256)
            && valid_hash(&first.comparison_sha256)
            && first.worker_sha256 != trials[1].worker_sha256,
        "invalid lesson identities"
    );
    for (t, (round, position, method)) in trials.iter().zip(schedule()) {
        ensure!(
            (t.round, t.position) == (round, position)
                && t.variant == VARIANTS[method]
                && t.rank_batch == BATCHES[method]
                && t.charts == CHARTS[method]
                && t.fit_ms > 0.
                && t.fit_ms < 1000. * t.elapsed_seconds
                && t.wall_seconds.is_finite()
                && t.elapsed_seconds <= t.wall_seconds
                && valid_hash(&t.worker_sha256)
                && t.worker_sha256 == trials[method].worker_sha256
                && t.content_sha256 == first.content_sha256
                && t.comparison_sha256 == first.comparison_sha256
                && t.peak_rss_bytes != Some(0)
                && t.peak_rss_mib
                    == t.peak_rss_bytes
                        .map(|n| (n as f64 * 100. / 1_048_576.).round_ties_even() / 100.),
            "invalid lesson trial: round {round}, position {position}"
        );
    }
    Ok(trials)
}

#[derive(Default)]
pub(in crate::compare) struct Summary {
    pub table: String,
    pub seconds: [[f64; 2]; 2],
    pub peaks: [[f64; 2]; 2],
}

// Reconstruct the notebook's comparison.csv from the independently recorded
// CLI scores, including the header and both temperatures.
fn comparison_digest(model: &Model) -> Result<String> {
    let mut csv = csv::Writer::from_writer(Vec::new());
    csv.write_record([
        "version",
        "seed",
        "content_sha256",
        "temperature",
        "rows",
        "accuracy",
        "log_loss",
        "brier_score",
        "expected_calibration_error",
    ])?;
    for (label, t, report) in [
        ("Unscaled", 1., &model.original),
        ("Scaled", model.calibration.temperature, &model.scaled),
    ] {
        csv.serialize((
            label,
            model.seed,
            &model.content_sha256,
            t,
            report.hits.last().context("missing Letters row count")?,
            report.accuracy,
            report.log_loss,
            report.brier_score,
            report.expected_calibration_error,
        ))?;
    }
    crate::install::sha256(csv.into_inner()?.as_slice())
}

pub(in crate::compare) fn published(dir: &Path, model: &Model) -> Result<Summary> {
    let sessions = [
        read(&dir.join(FILE))?,
        read(&dir.join("notebooks-rank-batches-repeat.csv"))?,
    ];
    let expected = comparison_digest(model)?;
    let mut summary = Summary::default();
    summary.table.push_str("| Session | Measurement ↓ | Full | Batched | Paired change | Lower in |\n| ---: | --- | ---: | ---: | ---: | ---: |\n");
    for (i, trials) in sessions.iter().enumerate() {
        ensure!(
            trials[0].worker_sha256 == sessions[0][0].worker_sha256
                && trials[0].content_sha256 == model.content_sha256
                && trials[0].comparison_sha256 == expected
                && trials.iter().all(|t| t.peak_rss_bytes.is_some()),
            "unexpected Letters lesson evidence"
        );
        let mut row = |name: &str, value: fn(&Trial) -> f64| -> Result<[f64; 2]> {
            let [mut full, mut batched] = VARIANTS.map(|m| {
                trials
                    .iter()
                    .filter(|t| t.variant == m)
                    .map(value)
                    .collect::<Vec<_>>()
            });
            let mut changes = full
                .iter()
                .zip(&batched)
                .map(|(a, b)| b - a)
                .collect::<Vec<_>>();
            let lower = changes.iter().filter(|&&v| v < 0.).count();
            let (a, b, delta) = (
                median(&mut full),
                median(&mut batched),
                median(&mut changes),
            );
            writeln!(
                summary.table,
                "| {} | {name} | {a:.3} | {b:.3} | {delta:+.3} | {lower}/6 |",
                i + 1
            )?;
            Ok([a, b])
        };
        summary.seconds[i] = row("Lesson (s)", |t| t.elapsed_seconds)?;
        row("Fit + load (s)", |t| t.fit_ms / 1e3)?;
        row("Rest of lesson (ms)", |t| {
            t.elapsed_seconds * 1e3 - t.fit_ms
        })?;
        row("Whole process (s)", |t| t.wall_seconds)?;
        summary.peaks[i] = row("Peak RAM (MiB)", |t| {
            t.peak_rss_bytes.unwrap() as f64 / 1_048_576.
        })?;
    }
    Ok(summary)
}
