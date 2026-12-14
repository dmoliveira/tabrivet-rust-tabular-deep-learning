//! Six diversity penalties on the frozen lesson 16 RankNet lists.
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
    /// RankNet best.safetensors from `cargo notebooks diversity` or `repeats`.
    #[arg(required_unless_present = "archive", conflicts_with = "archive")]
    model: Option<PathBuf>,
    /// Verify the archived comparison without scoring.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-diversity.json";
const AUDITED: &str = "e5814a7ca020799774612049ce32950d0fb8fa1df120d6781f86efcac3bde835";
const SIGNALS: [&str; 2] = ["text", "buyers"];
const MODES: [&str; 3] = ["direct", "cached", "parallel"];
const STORAGE: [usize; 3] = [1024, 66048, 66048];
const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (0, 2)];

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Row {
    pub penalty: usize,
    pub ranking_sha256: String,
    pub ndcg: f64,
    pub recall: f64,
    pub distinct: usize,
    pub repeat_hits: u64,
    pub first_time_hits: u64,
    pub pairs: u64,
    pub missing_pairs: u64,
    pub mean_positive_cosine: f64,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Report {
    signal: String,
    model_content_sha256: String,
    window_sha256: String,
    shoppers: usize,
    batch: usize,
    candidates: usize,
    slots: usize,
    rows: [Row; 6],
}

#[derive(Serialize, Deserialize)]
struct Timing {
    storage_bytes: usize,
    build_seconds: f64,
    rerank_seconds: f64,
    total_seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    #[serde(flatten)]
    timing: Timing,
}

#[derive(Serialize, Deserialize)]
struct Case {
    report: Report,
    trials: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    worker_sha256: String,
    cases: [Case; 2],
}

fn measure(bin: &Path, model: &Path, signal: &str) -> Result<Case> {
    let mut report = None;
    let mut trials = Vec::new();
    for (round, mode) in trials::schedule(&MODES) {
        let mut worker = Command::new(bin);
        worker.arg(model).args(["--signal", signal, "--mode", mode]);
        let mut job = timed(&worker, None, 0)?;
        let mut result = job["result"].take();
        let current: Report = serde_json::from_value(result["report"].take())?;
        ensure!(
            result["mode"] == mode
                && current.signal == signal
                && report.as_ref().is_none_or(|r| *r == current),
            "different diversity output: {signal} {mode} round {round}"
        );
        report = Some(current);
        if round > 0 {
            trials.push(Sample {
                trial: Trial::new(round, mode, &job)?,
                timing: serde_json::from_value(result)?,
            });
        }
    }
    Ok(Case {
        report: report.context("no measurements")?,
        trials,
    })
}

pub(super) struct Comparison {
    pub signal: &'static str,
    pub rows: [Row; 6],
    /// Direct, cached, parallel. Logical bytes exclude the feature matrices.
    pub storage_bytes: [usize; 3],
    pub build_ms: [f64; 3],
    pub rerank_ms: [f64; 3],
    pub wall_ms: [f64; 3],
    pub peak: [Option<f64>; 3],
    /// Direct → cached, cached → parallel, direct → parallel.
    pub paired_ms: [f64; 3],
    pub faster: [usize; 3],
}

pub(super) fn comparisons(dir: &Path, archive: bool) -> Result<Vec<Comparison>> {
    let path = dir.join(FILE);
    if archive {
        ensure!(
            digest(&path)? == AUDITED,
            "diversity archive differs from the audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(valid_hash(&study.worker_sha256), "invalid diversity worker");
    let [text, buyers] = study.cases.each_ref().map(|c| &c.report);
    let a = &text.rows[0];
    let b = &buyers.rows[0];
    ensure!(
        valid_hash(&text.model_content_sha256)
            && valid_hash(&text.window_sha256)
            && text.model_content_sha256 == buyers.model_content_sha256
            && text.window_sha256 == buyers.window_sha256
            && a.ranking_sha256 == b.ranking_sha256
            && a.ndcg == b.ndcg
            && a.recall == b.recall
            && a.distinct == b.distinct
            && a.repeat_hits == b.repeat_hits
            && a.first_time_hits == b.first_time_hits,
        "different RankNet, window or unpenalized lists"
    );
    if archive {
        let pools = read_json(&dir.join("native-pool-reuse.json"))?;
        let retail = &pools["cases"][0]["report"];
        let trained = read_json(&dir.join("native-hybrid.json"))?;
        let controls = read_json(&dir.join("native-repeats.json"))?;
        ensure!(
            text.model_content_sha256 == retail["model_content_sha256"]
                && text.window_sha256 == retail["window_sha256"]
                && text.model_content_sha256
                    == trained["compact_rerank"]["hybrid"]["model_content_sha256"]
                && text.window_sha256
                    == controls["cases"][0]["report"]["windows"][2]["window_sha256"],
            "different lesson 16 model or retail window"
        );
    }
    let mut output = Vec::new();
    for (signal, case) in SIGNALS.into_iter().zip(study.cases) {
        let r = case.report;
        ensure!(
            r.signal == signal
                && r.shoppers == 2920
                && r.batch == 128
                && r.candidates == 41
                && r.slots == 10,
            "unexpected {signal} protocol"
        );
        for (row, penalty) in r.rows.iter().zip([0, 2, 4, 8, 16, 32]) {
            ensure!(
                row.penalty == penalty
                    && valid_hash(&row.ranking_sha256)
                    && (0.0..=1.).contains(&row.ndcg)
                    && (0.0..=1.).contains(&row.recall)
                    && (10..=128).contains(&row.distinct)
                    && row.repeat_hits <= 5739
                    && row.first_time_hits <= 3476
                    && row.pairs == 131400
                    && row.missing_pairs == 0
                    && (0.0..=1.).contains(&row.mean_positive_cosine),
                "invalid {signal} report at penalty {penalty}"
            );
        }
        let times = case
            .trials
            .iter()
            .map(|s| s.trial.clone())
            .collect::<Vec<_>>();
        trials::check(&times, trials::schedule(&MODES))?;
        let mut build = [vec![], vec![], vec![]];
        let mut rerank = [vec![], vec![], vec![]];
        for Sample { trial, timing: t } in case.trials {
            let i = MODES
                .iter()
                .position(|&m| m == trial.mode())
                .context("unknown mode")?;
            ensure!(
                t.storage_bytes == STORAGE[i]
                    && t.build_seconds > 0.
                    && t.rerank_seconds > 0.
                    && t.build_seconds + t.rerank_seconds <= t.total_seconds
                    && t.total_seconds <= trial.wall_seconds(),
                "unexpected {signal} storage or time for {}",
                trial.mode()
            );
            build[i].push(1e3 * t.build_seconds);
            rerank[i].push(1e3 * t.rerank_seconds);
        }
        let mut wall_ms = [0.; 3];
        let mut peak = [None; 3];
        for (i, mode) in MODES.into_iter().enumerate() {
            (wall_ms[i], peak[i]) =
                trials::measurements(&times, mode).context("missing timings")?;
        }
        let mut paired_ms = [0.; 3];
        let mut faster = [0; 3];
        for (i, (from, to)) in PAIRS.into_iter().enumerate() {
            (paired_ms[i], faster[i]) = trials::paired_ms(&times, MODES[from], MODES[to])?;
        }
        output.push(Comparison {
            signal,
            rows: r.rows,
            storage_bytes: STORAGE,
            build_ms: build.map(|mut v| median(&mut v)),
            rerank_ms: rerank.map(|mut v| median(&mut v)),
            wall_ms,
            peak,
            paired_ms,
            faster,
        });
    }
    Ok(output)
}

pub fn run(args: Args) -> Result<()> {
    let dir = if let Some(model) = args.model {
        let worker = crate::artifact("diversity", &["--release", "--no-default-features"])?;
        let worker_sha256 = digest(&worker)?;
        let cases = [
            measure(&worker, &model, SIGNALS[0])?,
            measure(&worker, &model, SIGNALS[1])?,
        ];
        ensure!(
            digest(&worker)? == worker_sha256,
            "diversity worker changed"
        );
        let dir = crate::output_dir("diversity.")?;
        save(
            &dir.join(FILE),
            &serde_json::to_value(Study {
                worker_sha256,
                cases,
            })?,
        )?;
        dir
    } else {
        "benchmarks/results".into()
    };
    for c in comparisons(&dir, args.archive)? {
        println!(
            "{} · P · NDCG@10 ↑ · recall@10 ↑ · distinct · repeat hits ↑ · first-time hits ↑ · overlap ↓",
            c.signal
        );
        for r in &c.rows {
            println!(
                "{:2} · {:.5} · {:.5} · {} · {} · {} · {:.5}",
                r.penalty,
                r.ndcg,
                r.recall,
                r.distinct,
                r.repeat_hits,
                r.first_time_hits,
                r.mean_positive_cosine
            );
        }
        for (i, mode) in MODES.into_iter().enumerate() {
            println!(
                "{mode} · {} bytes · median ms: build {:.3}, six reranks {:.2}, wall {:.2} · peak {} MiB",
                c.storage_bytes[i],
                c.build_ms[i],
                c.rerank_ms[i],
                c.wall_ms[i],
                trials::format_mib(c.peak[i])
            );
        }
        for (i, (from, to)) in PAIRS.into_iter().enumerate() {
            println!(
                "{} → {} · paired wall {:+.2} ms · faster {}/6",
                MODES[from], MODES[to], c.paired_ms[i], c.faster[i]
            );
        }
    }
    println!("Verified {}", dir.display());
    Ok(())
}
