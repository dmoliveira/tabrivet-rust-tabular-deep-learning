//! Isolate the cost of exporting an SVG from the cost of detailed evaluation.
use super::{SEEDS, Study, artifacts::sidecar, digest, valid_hash};
use crate::{
    compare::{
        save,
        trials::{self, Trial},
    },
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fmt::Write, fs, path::Path, process::Command};

fn schedule(previous: bool) -> impl Iterator<Item = (usize, &'static str)> {
    trials::schedule(if previous {
        &["detailed", "svg", "previous"]
    } else {
        &["detailed", "svg"]
    })
}
const VARIANTS: [&str; 2] = ["original", "scaled"];
const RECORD: &str = "native-reliability.json";

#[derive(Serialize, Deserialize)]
struct Run {
    worker_sha256: String,
    previous_sha256: Option<String>,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
struct Case {
    dataset: String,
    variant: String,
    content_sha256: String,
    test_sha256: String,
    temperature_sha256: Option<String>,
    report_sha256: String,
    expected_calibration_error: f64,
    bands: usize,
    svg_sha256: String,
    svg_bytes: u64,
    trials: Vec<Trial>,
}

pub(super) fn measure(root: &Path, bin: &Path, previous: Option<&Path>) -> Result<()> {
    let study = Study::read(&root.join("study.json"))?;
    study.verify(root, bin)?;
    let out = crate::output_dir("reliability.")?;
    let mut run = Run {
        worker_sha256: digest(bin)?,
        previous_sha256: previous.map(digest).transpose()?,
        cases: Vec::new(),
    };
    for data in &study.datasets {
        let name = &data.name;
        let dir = root.join(name).join(SEEDS[0].to_string());
        let test = Path::new("examples").join(name).join("test.csv");
        for variant in VARIANTS {
            let reference = dir.join(format!("{variant}.json"));
            let report: Value = serde_json::from_slice(&fs::read(&reference)?)?;
            let temp = (variant == "scaled").then(|| sidecar(&dir, 0));
            let mut trials = Vec::new();
            let mut svg = None;
            // Warm up each mode once, including an actual file write for SVG.
            for (round, mode) in schedule(previous.is_some()) {
                let worker = if mode == "previous" {
                    previous.context("missing control")?
                } else {
                    bin
                };
                let mut cmd = Command::new(worker);
                cmd.arg("evaluate")
                    .arg(dir.join("best.safetensors"))
                    .arg(&test)
                    .args(["--threads", "1", "--batch-size", "512"]);
                if let Some(t) = &temp {
                    cmd.arg("--temperature").arg(t);
                }
                let path = out.join(format!("{name}-{variant}-{round}.svg"));
                if mode == "svg" {
                    cmd.arg("--reliability").arg(&path);
                } else {
                    cmd.arg("--detailed");
                }
                let job = timed(&cmd, None, 0)?;
                ensure!(
                    job["result"] == report,
                    "{name} {variant} {mode} changed the report"
                );
                if mode == "svg" {
                    let id = (digest(&path)?, fs::metadata(&path)?.len());
                    ensure!(
                        svg.get_or_insert_with(|| id.clone()) == &id,
                        "chart changed across trials"
                    );
                }
                if round > 0 {
                    trials.push(Trial::new(round, mode, &job)?);
                }
            }
            let (svg_sha256, svg_bytes) = svg.context("missing SVG")?;
            run.cases.push(Case {
                dataset: name.clone(),
                variant: variant.into(),
                content_sha256: data.models[0].content_sha256.clone(),
                test_sha256: digest(&test)?,
                temperature_sha256: temp.as_deref().map(digest).transpose()?,
                report_sha256: digest(&reference)?,
                expected_calibration_error: report["expected_calibration_error"]
                    .as_f64()
                    .context("missing ECE")?,
                bands: report["confidence_bins"]
                    .as_array()
                    .context("missing bands")?
                    .len(),
                svg_sha256,
                svg_bytes,
                trials,
            });
        }
    }
    ensure!(
        digest(bin)? == run.worker_sha256
            && previous.map(digest).transpose()? == run.previous_sha256,
        "worker changed during diagram study"
    );
    let table = run.summary(&study)?;
    save(&out.join(RECORD), &serde_json::to_value(&run)?)?;
    println!("{}\n{table}", out.display());
    Ok(())
}

impl Run {
    fn summary(&self, study: &Study) -> Result<String> {
        let previous = self.previous_sha256.is_some();
        ensure!(
            valid_hash(&self.worker_sha256)
                && self.previous_sha256.as_deref().is_none_or(valid_hash)
                && self.cases.len() == 2 * study.datasets.len(),
            "incomplete reliability run"
        );
        let mut table = String::from(
            "| Test CSV | Probabilities | Output | Wall ms ↓ | Peak MiB ↓ | SVG bytes |\n| --- | --- | --- | ---: | ---: | ---: |\n",
        );
        for (i, c) in self.cases.iter().enumerate() {
            let data = &study.datasets[i / 2];
            let model = &data.models[0];
            let scaled = i % 2 == 1;
            let report = if scaled {
                &model.scaled
            } else {
                &model.original
            };
            ensure!(
                c.dataset == data.name
                    && c.variant == VARIANTS[i % 2]
                    && c.content_sha256 == model.content_sha256
                    && c.test_sha256 == data.inputs[4]
                    && c.temperature_sha256.as_ref()
                        == scaled.then_some(&model.calibration.sidecar_sha256)
                    && c.expected_calibration_error == report.expected_calibration_error
                    && c.bands == report.confidence_bins.len()
                    && valid_hash(&c.report_sha256)
                    && valid_hash(&c.svg_sha256)
                    && c.svg_bytes > 0,
                "wrong reliability inputs or report"
            );
            trials::check(&c.trials, schedule(previous)).context("reliability trials")?;
            for (mode, label) in [
                ("previous", "Previous JSON"),
                ("detailed", "JSON"),
                ("svg", "JSON + SVG"),
            ] {
                let Some((wall, peak)) = trials::medians(&c.trials, mode) else {
                    continue;
                };
                let bytes = if mode == "svg" {
                    c.svg_bytes.to_string()
                } else {
                    "—".into()
                };
                writeln!(
                    table,
                    "| {} | {} | {label} | {wall:.3} | {peak} | {bytes} |",
                    c.dataset, c.variant
                )?;
            }
        }
        Ok(table)
    }
}

pub(in crate::compare) fn published(dir: &Path, study: &Study) -> Result<String> {
    let run: Run = serde_json::from_slice(&fs::read(dir.join(RECORD))?)?;
    let repeat: Run =
        serde_json::from_slice(&fs::read(dir.join("native-reliability-repeat.json"))?)?;
    let table = run.summary(study)?;
    let second = repeat.summary(study)?;
    ensure!(
        run.previous_sha256.as_ref() == Some(&study.worker_sha256)
            && repeat.previous_sha256.is_none()
            && run.worker_sha256 == repeat.worker_sha256,
        "expected the same SVG build with and without the confidence study CLI as control"
    );
    for (a, b) in run.cases.iter().zip(&repeat.cases) {
        ensure!(
            a.svg_sha256 == b.svg_sha256
                && a.svg_bytes == b.svg_bytes
                && a.report_sha256 == b.report_sha256,
            "detailed report or diagram changed on repeat"
        );
        if a.dataset == "letters" {
            let asset = if a.variant == "original" {
                "letters-reliability.svg"
            } else {
                "letters-scaled.svg"
            };
            let path = Path::new("docs/assets").join(asset);
            ensure!(
                a.svg_sha256 == digest(&path)? && a.svg_bytes == fs::metadata(&path)?.len(),
                "published diagram differs from measured output: {asset}"
            );
        }
    }
    Ok(format!(
        "**Session 1 · All six orders including the previous CLI**\n\n{table}\n**Session 2 · Three alternating pairs in each order**\n\n{second}"
    ))
}
