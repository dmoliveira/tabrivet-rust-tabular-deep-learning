//! Paired reranking of the lesson 16 pools with two overlap controls.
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
    /// RankNet best.safetensors from `cargo notebooks repeats`.
    #[arg(required_unless_present = "archive", conflicts_with = "archive")]
    model: Option<PathBuf>,
    /// Check the archived comparison without fitting or scoring.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-pool-reuse.json";
const MODES: &[&str] = &["separate", "shared"];
const CASES: [&str; 3] = ["retail", "repeated", "disjoint"];

#[derive(Serialize, Deserialize, PartialEq)]
struct Report {
    scenario: String,
    batch: usize,
    slots: usize,
    model_content_sha256: String,
    window_sha256: String,
    pool_sha256: [String; 3],
    memberships: [u64; 3],
    returned: usize,
    empty: usize,
    ranking_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    network_rows: u64,
    rank_seconds: f64,
    total_seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct Case {
    report: Report,
    trials: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    worker_sha256: String,
    cases: Vec<Case>,
}

fn measure(bin: &Path, model: &Path, scenario: &str) -> Result<Case> {
    let mut report = None;
    let mut trials = Vec::new();
    for (round, mode) in trials::schedule(MODES) {
        let mut worker = Command::new(bin);
        worker.arg(model).args(["--scenario", scenario]);
        if mode == "separate" {
            worker.arg("--separate");
        }
        let mut job = timed(&worker, None, 0)?;
        let mut result = job["result"].take();
        let current: Report = serde_json::from_value(result["report"].take())?;
        ensure!(
            result["separate"] == (mode == "separate")
                && report.as_ref().is_none_or(|r| *r == current),
            "different pools, order or scores: {scenario} round {round}"
        );
        report = Some(current);
        if round > 0 {
            trials.push(Sample {
                trial: Trial::new(round, mode, &job)?,
                network_rows: result["network_rows"]
                    .as_u64()
                    .context("missing row count")?,
                rank_seconds: result["rank_seconds"]
                    .as_f64()
                    .context("missing ranking time")?,
                total_seconds: result["total_seconds"]
                    .as_f64()
                    .context("missing worker time")?,
            });
        }
    }
    Ok(Case {
        report: report.context("no measurements")?,
        trials,
    })
}

pub(super) struct Comparison {
    pub title: &'static str,
    pub rows: [u64; 2],
    pub rank_ms: [f64; 2],
    pub wall_ms: [f64; 2],
    pub peak: [Option<f64>; 2],
    pub paired_ms: f64,
    pub faster: usize,
}

pub(super) fn comparisons(dir: &Path, archive: bool) -> Result<Vec<Comparison>> {
    let study: Study = serde_json::from_value(read_json(&dir.join(FILE))?)?;
    ensure!(
        valid_hash(&study.worker_sha256) && study.cases.len() == CASES.len(),
        "invalid pool study"
    );
    let retail = &study.cases[0].report;
    if archive {
        let controls = read_json(&dir.join("native-repeats.json"))?;
        let window = &controls["cases"][0]["report"]["windows"][2];
        let trained = read_json(&dir.join("native-hybrid.json"))?;
        ensure!(
            retail.model_content_sha256
                == trained["compact_rerank"]["hybrid"]["model_content_sha256"]
                && retail.window_sha256 == window["window_sha256"]
                && retail.pool_sha256[0] == window["rows"][0]["candidates_sha256"]
                && retail.pool_sha256[1] == window["rows"][4]["candidates_sha256"],
            "different RankNet, shoppers, votes or bonus"
        );
    }
    // Independently rebuilt using the 373,760 full-catalog CLI scores.
    let references = [
        (
            [126080, 126862, 121945],
            152530,
            87600,
            0,
            "939b43aefa092557b0e3655ee8cc6a9b413f1533d2d439585dd88e204b4481a2",
        ),
        (
            [126080; 3],
            126080,
            87600,
            0,
            "db1fd488004f646b71c712d04a5b1f5338b15b5507023b7c48cc72f740c235ad",
        ),
        (
            [126080, 7825, 18625],
            152530,
            49274,
            1996,
            "2aebe41310276fe7f0ca4c080c32ac9c620851ea85bcb9249145aa39d9cd867f",
        ),
    ];
    let mut output = vec![];
    for (i, case) in study.cases.iter().enumerate() {
        let r = &case.report;
        let (members, union, returned, empty, digest) = references[i];
        ensure!(
            r.scenario == CASES[i]
                && r.batch == 128
                && r.slots == 10
                && r.window_sha256 == retail.window_sha256
                && valid_hash(&r.window_sha256)
                && r.model_content_sha256 == retail.model_content_sha256
                && valid_hash(&r.model_content_sha256)
                && r.pool_sha256.iter().all(|s| valid_hash(s))
                && r.pool_sha256[0] == retail.pool_sha256[0]
                && (i != 1 || r.pool_sha256.iter().all(|s| *s == retail.pool_sha256[0]))
                && r.memberships == members
                && r.returned == returned
                && r.empty == empty
                && valid_hash(&r.ranking_sha256)
                && (!archive || r.ranking_sha256 == digest),
            "unexpected {} output",
            CASES[i]
        );
        let rows = [members.iter().sum(), union];
        let times = case
            .trials
            .iter()
            .map(|s| s.trial.clone())
            .collect::<Vec<_>>();
        trials::check(&times, trials::schedule(MODES))?;
        let mut rank = [vec![], vec![]];
        for (s, (_, mode)) in case.trials.iter().zip(trials::schedule(MODES).skip(2)) {
            let j = usize::from(mode == "shared");
            ensure!(
                s.network_rows == rows[j]
                    && s.rank_seconds > 0.
                    && s.rank_seconds <= s.total_seconds
                    && s.total_seconds <= s.trial.wall_seconds(),
                "unexpected network row count or time"
            );
            rank[j].push(1e3 * s.rank_seconds);
        }
        let (a, first) = trials::measurements(&times, MODES[0]).context("missing separate")?;
        let (b, second) = trials::measurements(&times, MODES[1]).context("missing shared")?;
        let (paired_ms, faster) = trials::paired_ms(&times, MODES[0], MODES[1])?;
        output.push(Comparison {
            title: ["Retail", "Votes × 3", "Disjoint"][i],
            rows,
            rank_ms: rank.map(|mut v| median(&mut v)),
            wall_ms: [a, b],
            peak: [first, second],
            paired_ms,
            faster,
        });
    }
    Ok(output)
}

pub fn run(args: Args) -> Result<()> {
    let dir = if let Some(model) = args.model {
        let worker = crate::artifact("pool_reuse", &["--release", "--no-default-features"])?;
        let worker_sha256 = digest(&worker)?;
        let cases = CASES
            .into_iter()
            .map(|scenario| measure(&worker, &model, scenario))
            .collect::<Result<Vec<_>>>()?;
        ensure!(digest(&worker)? == worker_sha256, "pool worker changed");
        let dir = crate::output_dir("pool-reuse.")?;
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
    println!("Separate → shared · same top-ten scores and IDs · medians of six processes");
    for c in comparisons(&dir, args.archive)? {
        println!(
            "{} · rows {} → {} · rank ms ↓ {:.2} → {:.2} · wall ms ↓ {:.2} → {:.2} · paired {:+.2} ms · faster {}/6 · peak MiB ↓ {} → {}",
            c.title,
            c.rows[0],
            c.rows[1],
            c.rank_ms[0],
            c.rank_ms[1],
            c.wall_ms[0],
            c.wall_ms[1],
            c.paired_ms,
            c.faster,
            trials::format_mib(c.peak[0]),
            trials::format_mib(c.peak[1])
        );
    }
    println!("Verified {}", dir.display());
    Ok(())
}
