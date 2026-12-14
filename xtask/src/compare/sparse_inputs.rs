//! Frozen lesson 10 validation pass, with one encoded matrix per batch.
pub(crate) mod reuse;

use super::{
    digest, read_json,
    report::median,
    save,
    trials::{self, Trial},
    valid_hash,
};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// The next/best.safetensors model from `cargo notebooks clicks`.
    #[arg(required_unless_present = "archive", conflicts_with = "archive")]
    model: Option<PathBuf>,
    /// Verify the archived comparison without scoring.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-sparse-inputs.json";
const AUDITED: &str = "0b8ba010b0b96fd847f9a1992a9037fb0da4a8e19949c96b3b4585bee25acb27";
const VALIDATION: &str = "ddf133d0005cba8e2d682938ded8e0ff28c300ea8a549863c7f7472370033489";
const VISITORS: usize = 37_053;
const BATCHES: [usize; 3] = [256, 8192, VISITORS];
const MODES: [&str; 3] = ["dense", "csr", "parallel"];
const THREADS: [usize; 3] = [1, 1, 4];
const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (0, 2)];

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Report {
    pub model_content_sha256: String,
    validation_sha256: String,
    visitors: usize,
    inputs: usize,
    width: usize,
    nonzero: usize,
    top1: usize,
    top3: usize,
    pub examples: [[(u32, f32); 9]; 10],
    inputs_sha256: String,
    predictions_sha256: String,
    embeddings_sha256: String,
}

impl Report {
    fn check(&self) -> Result<()> {
        ensure!(
            valid_hash(&self.model_content_sha256) && self.validation_sha256 == VALIDATION,
            "expected the lesson 10 validation CSV and a verified checkpoint"
        );
        ensure!(
            (self.visitors, self.inputs, self.width) == (VISITORS, 103, 32)
                && self.nonzero == VISITORS * 9
                && self.top1 <= self.top3
                && self.top3 <= VISITORS
                && self.examples.iter().all(|row| {
                    row.windows(2).all(|w| w[0].0 < w[1].0)
                        && row
                            .iter()
                            .all(|&(j, x)| j < 103 && x.is_finite() && x != 0.)
                })
                && valid_hash(&self.inputs_sha256)
                && valid_hash(&self.predictions_sha256)
                && valid_hash(&self.embeddings_sha256),
            "invalid lesson 10 validation results"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Timing {
    threads: usize,
    max_input_bytes: usize,
    transform_seconds: f64,
    predict_seconds: f64,
    embed_seconds: f64,
    check_seconds: f64,
    total_seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    #[serde(flatten)]
    timing: Timing,
}

impl Sample {
    fn check(&self, batch: usize, i: usize, offset_bytes: usize) -> Result<[f64; 4]> {
        let t = &self.timing;
        let stages = [
            t.transform_seconds,
            t.predict_seconds,
            t.embed_seconds,
            t.check_seconds,
        ];
        // CSR uses one (u32, f32) per entry plus native row offsets.
        let bytes = if i == 0 {
            batch * 103 * 4
        } else {
            batch * 9 * 8 + (batch + 1) * offset_bytes
        };
        ensure!(
            t.threads == THREADS[i]
                && t.max_input_bytes == bytes
                && stages.iter().all(|&s| s > 0.)
                && stages.iter().sum::<f64>() <= t.total_seconds
                && t.total_seconds <= self.trial.wall_seconds(),
            "invalid {} timing, threads or input bytes at batch {batch}",
            MODES[i]
        );
        Ok(stages)
    }
}

#[derive(Serialize, Deserialize)]
struct Case {
    batch: usize,
    trials: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    worker_sha256: String,
    // Every worker, including all warmups, must match this one report.
    report: Report,
    cases: [Case; 3],
}

struct Worker<'a> {
    bin: &'a Path,
    model: &'a Path,
    reference: Option<Report>,
}

impl Worker<'_> {
    fn sample(
        &mut self,
        batch: usize,
        mode: &str,
        round: usize,
        pass: Option<&str>,
    ) -> Result<Sample> {
        let mut worker = Command::new(self.bin);
        worker
            .arg(self.model)
            .args(["--mode", mode, "--batch"])
            .arg(batch.to_string());
        if let Some(pass) = pass {
            worker.args(["--pass", pass]);
        }
        let mut job = timed(&worker, None, 0)?;
        let mut result = job["result"].take();
        let report: Report = serde_json::from_value(result["report"].take())?;
        report.check()?;
        ensure!(
            result["mode"] == mode
                && result["batch"] == batch
                && result["pass"].as_str() == pass
                && self.reference.as_ref().is_none_or(|r| *r == report),
            "different validation results: batch {batch}, {mode}, {pass:?}, round {round}"
        );
        self.reference.get_or_insert(report);
        Ok(Sample {
            trial: Trial::new(round, pass.unwrap_or(mode), &job)?,
            timing: serde_json::from_value(result)?,
        })
    }

    fn measure(&mut self, batch: usize) -> Result<Case> {
        let mut trials = Vec::new();
        for (round, mode) in trials::schedule(&MODES) {
            let sample = self.sample(batch, mode, round, None)?;
            if round > 0 {
                trials.push(sample);
            }
        }
        Ok(Case { batch, trials })
    }
}

fn study<T>(
    model: &Path,
    measure: impl FnOnce(&mut Worker<'_>) -> Result<T>,
) -> Result<(String, Report, T)> {
    let bin = crate::artifact("sparse_inputs", &["--release", "--no-default-features"])?;
    let hash = digest(&bin)?;
    let mut worker = Worker {
        bin: &bin,
        model,
        reference: None,
    };
    let cases = measure(&mut worker)?;
    ensure!(digest(&bin)? == hash, "sparse-input worker changed");
    Ok((
        hash,
        worker.reference.context("no validation results")?,
        cases,
    ))
}

/// Per-mode medians in dense/1, CSR/1, CSR/4 order. Peak is process MiB.
#[derive(Serialize)]
pub(super) struct Comparison {
    pub batch: usize,
    pub max_input_bytes: [usize; 3],
    pub transform_ms: [f64; 3],
    pub predict_ms: [f64; 3],
    pub embed_ms: [f64; 3],
    pub check_ms: [f64; 3],
    pub wall_ms: [f64; 3],
    pub unchecked_wall_ms: [f64; 3],
    pub peak: [Option<f64>; 3],
    /// Within-round wall changes excluding checks: dense → CSR, CSR → parallel, dense → parallel.
    pub paired_ms: [f64; 3],
    pub faster: [usize; 3],
}

pub(super) fn comparisons(dir: &Path, archive: bool) -> Result<(Report, Vec<Comparison>)> {
    let path = dir.join(FILE);
    if archive {
        ensure!(
            digest(&path)? == AUDITED,
            "sparse-input archive differs from the audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(
        valid_hash(&study.worker_sha256),
        "invalid sparse-input worker"
    );
    let r = study.report;
    r.check()?;
    if archive {
        let clicks = read_json(&dir.join("native-msnbc-be2e577.json"))?;
        let hits = &clicks["validation"]["network"]["top_k_hits"];
        ensure!(
            clicks["content_sha256"] == r.model_content_sha256
                && clicks["source_sha256"]["validation.csv"] == r.validation_sha256
                && hits[0] == r.top1
                && hits[2] == r.top3,
            "different lesson 10 model, validation input or hits"
        );
    }
    let offset_bytes = if archive { 8 } else { size_of::<usize>() };
    let mut output = Vec::new();
    for (batch, case) in BATCHES.into_iter().zip(study.cases) {
        ensure!(case.batch == batch, "unexpected batch size");
        let times = case
            .trials
            .iter()
            .map(|s| s.trial.clone())
            .collect::<Vec<_>>();
        trials::check(&times, trials::schedule(&MODES))?;
        let mut wall_ms = [0.; 3];
        let mut peak = [None; 3];
        let mut max_input_bytes = [0; 3];
        let mut values = [[[0.; 6]; 5]; 3];
        for (i, mode) in MODES.into_iter().enumerate() {
            (wall_ms[i], peak[i]) =
                trials::measurements(&times, mode).context("missing timings")?;
            let samples = case.trials.iter().filter(|s| s.trial.mode() == mode);
            for (j, sample) in samples.enumerate() {
                let stages = sample.check(batch, i, offset_bytes)?;
                max_input_bytes[i] = sample.timing.max_input_bytes;
                for (stage, seconds) in stages.into_iter().enumerate() {
                    values[i][stage][j] = 1e3 * seconds;
                }
                values[i][4][j] = 1e3 * (sample.trial.wall_seconds() - sample.timing.check_seconds);
            }
        }
        // Schedule validation guarantees six matching rounds in each mode.
        let mut paired_ms = [0.; 3];
        let mut faster = [0; 3];
        for (i, (from, to)) in PAIRS.into_iter().enumerate() {
            let mut changes: [f64; 6] =
                std::array::from_fn(|j| values[to][4][j] - values[from][4][j]);
            faster[i] = changes.iter().filter(|&&d| d < 0.).count();
            paired_ms[i] = median(&mut changes);
        }
        let stage = |index: usize| values.map(|mut v| median(&mut v[index]));
        output.push(Comparison {
            batch,
            max_input_bytes,
            transform_ms: stage(0),
            predict_ms: stage(1),
            embed_ms: stage(2),
            check_ms: stage(3),
            unchecked_wall_ms: stage(4),
            wall_ms,
            peak,
            paired_ms,
            faster,
        });
    }
    Ok((r, output))
}

pub fn run(args: Args) -> Result<()> {
    let dir = if let Some(model) = args.model {
        let (worker_sha256, report, cases) = study(&model, |w| {
            let [a, b, c] = BATCHES;
            Ok([w.measure(a)?, w.measure(b)?, w.measure(c)?])
        })?;
        let study = Study {
            worker_sha256,
            report,
            cases,
        };
        let dir = crate::output_dir("sparse-inputs.")?;
        save(&dir.join(FILE), &serde_json::to_value(study)?)?;
        dir
    } else {
        "benchmarks/results".into()
    };
    let (r, results) = comparisons(&dir, args.archive)?;
    println!(
        "{VISITORS} visitors · {} nonzeros · top-1 {} · top-3 {}",
        r.nonzero, r.top1, r.top3
    );
    println!(
        "Check includes nonzero scan, input/output hashes and hits. Adjusted wall subtracts each run's check before pairing and taking medians."
    );
    for c in results {
        println!("Batch {} · median ms", c.batch);
        for (i, mode) in MODES.into_iter().enumerate() {
            println!(
                "{mode}/{} · max {} bytes · transform {:.2}, predict {:.2}, embed {:.2}, check {:.2}, wall {:.2}, adjusted {:.2} · peak {} MiB",
                THREADS[i],
                c.max_input_bytes[i],
                c.transform_ms[i],
                c.predict_ms[i],
                c.embed_ms[i],
                c.check_ms[i],
                c.wall_ms[i],
                c.unchecked_wall_ms[i],
                trials::format_mib(c.peak[i])
            );
        }
        for (i, (from, to)) in PAIRS.into_iter().enumerate() {
            println!(
                "{} → {} · paired adjusted wall {:+.2} ms · faster {}/6",
                MODES[from], MODES[to], c.paired_ms[i], c.faster[i]
            );
        }
    }
    println!("Verified {}", dir.display());
    Ok(())
}
