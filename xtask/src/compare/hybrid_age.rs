//! Rehearse all four fixed policies and verify the existing retrieval
//! controls before handing the locked worker a later period.
#[path = "../../../benchmarks/native/hybrid_age/design.rs"]
mod design;
mod lock;

use super::{
    digest, invoke,
    purchases::{BUDGET, DRAWS, HALF_LIFE, INPUTS, POOL, SEED, WIDTHS, hash},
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

pub fn run(args: Args) -> Result<()> {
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
