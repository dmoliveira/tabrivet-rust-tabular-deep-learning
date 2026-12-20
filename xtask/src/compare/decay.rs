//! Select once on two earlier windows. The later worker receives only
//! locked weights and the hand-off is saved before it sees October labels.
mod costs;
#[path = "../../../benchmarks/native/decay/design.rs"]
mod design;
mod replay;
mod selection;

use super::{
    digest, invoke,
    purchases::{self, BUDGET, DRAWS, HALF_LIFE, POOL, Query, SEED, WIDTHS, hash, passes},
    read_json, save, valid_hash,
};
use crate::{artifact, output_dir};
use anyhow::{Context, Result, ensure};
use design::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "benchmarks/results";
const PLAN: &str = "5aa580bc56b87d2763de0a7bcf72d10b5817f81c4cb34f1c0251a884cf5e643d";
const CONTROL: &str = "8ac9d79faacc86cdea5813d8f3a729d93009663d19ceb79b00838cacf13499ee";
const LOCK: &str = "native-decay-lock.json";
const AUDITED_LOCK: &str = "4b4e57964d96a33de25de7270af998d63ffc5f654195b9b8bf8ae1f317e550e1";
const RAW: &str = "native-decay.json";
const EFFECTS: &str = "native-decay-effects.json";

#[derive(clap::Args)]
#[group(multiple = false)]
pub struct Args {
    /// Verify the selection in a local study directory.
    #[arg(long)]
    check_lock: Option<PathBuf>,
    /// Score the locked October–November comparison and time both rules.
    #[arg(long, value_name = "STUDY_DIR")]
    collect: Option<PathBuf>,
    /// Rebuild a local report from saved lists, scores and process records.
    #[arg(long, value_name = "STUDY_DIR")]
    replay: Option<PathBuf>,
    /// Recompute the published holdout and cost comparisons offline.
    #[arg(long)]
    archive: bool,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Lock {
    protocol_sha256: String,
    control_sha256: String,
    worker_sha256: String,
    settings: Value,
    inputs: [Value; 2],
    selection: [Value; 2],
    means: [[f64; GRID.len()]; RULES.len()],
    weights: [f32; RULES.len()],
    rehearsal: [Value; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    lock_sha256: String,
    worker_sha256: String,
    threads: usize,
    cases: [Case; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    report: Value,
    queries_sha256: String,
    batch: Vec<costs::Sample>,
    calls: Vec<costs::Sample>,
}

fn trace_path(dir: &Path, width: usize) -> PathBuf {
    dir.join(format!("native-decay-{width}.json.gz"))
}

fn read_trace(
    path: &Path,
    width: usize,
    w: &Value,
    weights: [f32; 3],
) -> Result<Vec<Query<{ METHODS.len() }>>> {
    ensure!(
        w["weights"] == json!(weights) && hash(&w["scale_sha256"]),
        "invalid bonus or scale"
    );
    purchases::read(path, width, w, METHODS)
}

fn collect(dir: &Path) -> Result<()> {
    let lock = Lock::read(dir)?;
    let lock_sha256 = digest(&dir.join(LOCK))?;
    let output = dir.join(RAW);
    ensure!(!output.try_exists()?, "already collected this study");
    for width in WIDTHS {
        ensure!(
            !trace_path(dir, width).try_exists()?,
            "existing {width}-item trace"
        );
    }
    let bin = worker()?;
    let check = || -> Result<()> {
        ensure!(
            digest(&dir.join(LOCK))? == lock_sha256 && digest(&bin)? == lock.worker_sha256,
            "different lock or executable; select and collect with the same build"
        );
        lock.check_inputs()
    };
    check()?;
    let case = |i: usize| -> Result<Case> {
        let width = WIDTHS[i];
        let path = trace_path(dir, width);
        let report = invoke(
            command(&bin, i, "holdout")?
                .arg(weight_arg(lock.weights))
                .arg(&path),
        )?;
        let queries_sha256 = digest(&path)?;
        let rows = read_trace(&path, width, &report, lock.weights)?;
        println!(
            "{width} products · {} shoppers · {} buyers · timing both policies",
            rows.len(),
            rows.iter().filter(|q| !q.labels.is_empty()).count()
        );
        let batch = costs::collect(&bin, i, &report, false)?;
        let calls = costs::collect(&bin, i, &report, true)?;
        Ok(Case {
            report,
            queries_sha256,
            batch,
            calls,
        })
    };
    let cases = [case(0)?, case(1)?];
    check()?;
    save(
        &output,
        &json!(Study {
            lock_sha256,
            worker_sha256: lock.worker_sha256,
            threads: 1,
            cases,
        }),
    )?;
    println!(
        "Saved 14 reports and 104 process records in {}",
        output.display()
    );
    Ok(())
}

fn worker() -> Result<PathBuf> {
    artifact("decay_study", &["--release", "--no-default-features"])
}

fn command(bin: &Path, i: usize, stage: &str) -> Result<Command> {
    let mut cmd = Command::new(bin);
    cmd.env("RAYON_NUM_THREADS", "1")
        .arg(purchases::input_dir(i)?)
        .arg(stage);
    Ok(cmd)
}

fn weight_arg(weights: [f32; 3]) -> String {
    weights.map(|w| w.to_string()).join(",")
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| (0.0..=1.0).contains(x))
        .context("invalid quality score")
}

pub(super) fn reports(dir: &Path) -> Result<([Value; 2], Value)> {
    let (study, effects) = replay::verified(dir)?;
    Ok((study.cases.map(|case| case.report), effects))
}

/// Reuse the original buyer histories, gaps and target IDs as a control
/// for later retrieval experiments, without running any resampling.
pub(super) fn population(catalog: usize) -> Result<(Value, Vec<Query<{ METHODS.len() }>>)> {
    let dir = Path::new(RESULTS);
    let lock = Lock::read(dir)?;
    let study = replay::read(dir, &lock)?;
    let w = &study.cases[catalog].report;
    let width = WIDTHS[catalog];
    let rows = read_trace(&trace_path(dir, width), width, w, lock.weights)?;
    Ok((w.clone(), rows))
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
        let dir = output_dir("decay.")?;
        println!("Selection and rehearsal: {}", dir.display());
        let lock = Lock::select(&worker()?)?;
        save(&dir.join(LOCK), &serde_json::to_value(lock)?)?;
        dir
    };
    let lock = Lock::read(&dir)?;
    println!("April–July · mean buyer NDCG@10 ↑ · 2,877 products");
    for (i, rule) in RULES.into_iter().enumerate() {
        println!(
            "{rule} · weight {} · {:?}",
            lock.weights[i],
            lock.means[i].map(|x| format!("{x:.6}"))
        );
    }
    println!("August–September controls matched on both catalogs.");
    Ok(())
}
