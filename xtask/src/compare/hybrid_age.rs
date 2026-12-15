//! Rehearse four fixed policies, score the locked comparison once and
//! reconstruct all shopper and timing comparisons from the archive.
mod costs;
#[path = "../../../benchmarks/native/hybrid_age/design.rs"]
mod design;
mod lock;
mod replay;

use super::{
    digest, invoke,
    purchases::{self, BUDGET, DRAWS, HALF_LIFE, INPUTS, POOL, SEED, WIDTHS, hash},
    read_json, save, valid_hash,
};
use crate::{artifact, output_dir};
use anyhow::{Context, Result, ensure};
use design::*;
use lock::Lock;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "benchmarks/results";
const LOCK: &str = "native-hybrid-age-lock.json";
const RAW: &str = "native-hybrid-age.json";
const EFFECTS: &str = "native-hybrid-age-effects.json";
const ORDERS: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
const CASES: [(usize, Cohort); 4] = [
    (0, Cohort::All),
    (0, Cohort::Incoming),
    (1, Cohort::All),
    (1, Cohort::Incoming),
];

#[derive(clap::Args)]
#[group(multiple = false)]
pub struct Args {
    /// Verify all earlier windows in a study directory, without scoring.
    #[arg(long)]
    check_lock: Option<PathBuf>,
    /// Score October–November once, then time the four rules in fresh processes.
    #[arg(long, value_name = "STUDY_DIR")]
    collect: Option<PathBuf>,
    /// Reconstruct a local run from its saved lists, timings and process records.
    #[arg(long, value_name = "STUDY_DIR")]
    replay: Option<PathBuf>,
    /// Check the published shopper and process comparisons offline.
    #[arg(long)]
    archive: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    lock_sha256: String,
    worker_sha256: String,
    threads: usize,
    cases: [Case; CASES.len()],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    report: Value,
    queries_sha256: String,
    samples_sha256: String,
    batch: Vec<costs::Sample>,
    calls: Vec<costs::Sample>,
}

fn path(dir: &Path, i: usize, suffix: &str) -> PathBuf {
    let (catalog, cohort) = CASES[i];
    dir.join(format!(
        "native-hybrid-age-{}-{}.{suffix}",
        WIDTHS[catalog],
        cohort.name()
    ))
}

fn collect(dir: &Path) -> Result<()> {
    let lock = Lock::read(dir)?;
    let lock_sha256 = digest(&dir.join(LOCK))?;
    let raw = dir.join(RAW);
    ensure!(
        !raw.try_exists()? && !dir.join(EFFECTS).try_exists()?,
        "already collected this study"
    );
    for i in 0..CASES.len() {
        for suffix in ["json.gz", "u64.gz", "report.json"] {
            ensure!(
                !path(dir, i, suffix).try_exists()?,
                "existing output for case {i}"
            );
        }
    }
    let bin = worker()?;
    let check = || -> Result<()> {
        ensure!(
            digest(&dir.join(LOCK))? == lock_sha256 && digest(&bin)? == lock.worker_sha256,
            "rehearse and collect with the same worker and lock"
        );
        lock.check_inputs()
    };
    check()?;
    let measure = |i: usize| -> Result<Case> {
        let (c, cohort) = CASES[i];
        let trace = path(dir, i, "json.gz");
        let samples = path(dir, i, "u64.gz");
        let report = invoke(command(&bin, i, "holdout").arg(&trace))?;
        // Preserve the scored report independently of later timing jobs.
        save(&path(dir, i, "report.json"), &report)?;
        lock::check_window(&report, i, FINAL)?;
        let rows = purchases::read(&trace, WIDTHS[c], &report, RULES.map(Rule::name))?;
        println!(
            "{} products · {} · {} queries, {} buyers · timing batches and sessions",
            WIDTHS[c],
            cohort.name(),
            rows.len(),
            rows.iter().filter(|q| !q.labels.is_empty()).count()
        );
        drop(rows);
        let batch = costs::collect(&bin, i, &report, None)?;
        let calls = costs::collect(&bin, i, &report, Some(&samples))?;
        Ok(Case {
            report,
            queries_sha256: digest(&trace)?,
            samples_sha256: digest(&samples)?,
            batch,
            calls,
        })
    };
    let cases = [measure(0)?, measure(1)?, measure(2)?, measure(3)?];
    check()?;
    save(
        &raw,
        &json!(Study {
            lock_sha256,
            worker_sha256: lock.worker_sha256,
            threads: 1,
            cases
        }),
    )?;
    println!(
        "Saved 16 scored pools and 288 process records in {}",
        dir.display()
    );
    Ok(())
}

fn worker() -> Result<PathBuf> {
    artifact("hybrid_age", &["--release", "--no-default-features"])
}

fn command(bin: &Path, case: usize, stage: &str) -> Command {
    let (catalog, cohort) = CASES[case];
    let mut cmd = Command::new(bin);
    cmd.env("RAYON_NUM_THREADS", "1")
        .args([INPUTS[catalog], cohort.name(), stage]);
    cmd
}

fn count(v: &Value) -> Result<u64> {
    v.as_u64()
        .filter(|&x| x <= 1 << 31)
        .context("invalid study count")
}

pub(super) fn reports(dir: &Path) -> Result<([Value; CASES.len()], Value)> {
    let (study, effects) = replay::verified(dir)?;
    Ok((study.cases.map(|case| case.report), effects))
}

pub fn run(args: Args) -> Result<()> {
    if let Some(dir) = args.collect {
        collect(&dir)?;
        return replay::run(&dir);
    }
    if let Some(dir) = args.replay {
        return replay::run(&dir);
    }
    if args.archive {
        return replay::run(Path::new(RESULTS));
    }
    let dir = if let Some(dir) = args.check_lock {
        dir
    } else {
        let dir = output_dir("hybrid-age.")?;
        println!("Rehearsal: {}", dir.display());
        let lock = Lock::rehearse(&worker()?)?;
        save(&dir.join(LOCK), &json!(lock))?;
        dir
    };
    let lock = Lock::read(&dir)?;
    println!("Verified four rules in 12 windows, including both August controls per catalog.");
    for ((catalog, cohort), windows) in CASES.into_iter().zip(lock.rehearsal) {
        let w = &windows[2];
        let r = &w["methods"]["count"]["report"]["recommendations"]["ranking"];
        println!(
            "{} products · {} · Count: {} queries, {} buyers, {} scores",
            WIDTHS[catalog],
            cohort.name(),
            r["groups"],
            count(&r["groups"])? - count(&r["skipped_zero_gain"])?,
            r["rows"],
        );
    }
    Ok(())
}
