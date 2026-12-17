//! Fit graphs on the same reference shoppers and retrieve with identical
//! count queries. Validate earlier windows before scoring the last period.
mod controls;

use super::{
    buyer_design::*,
    digest, document, invoke,
    purchases::{BUDGET, DRAWS, GRAPH_CASES as CASES, INPUTS, POOL, SEED, WIDTHS, hash},
    read_json, save, valid_hash,
};
use anyhow::{Context, Result, ensure};
use controls::Controls;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "benchmarks/results";
const LOCK: &str = "native-buyer-bm25-lock.json";
const REHEARSED: &str = "62ebdb175cd7ef4b82192ef357c4af702ff16c6936c68154999a1627ddf572af";
const PLAN: &str = "804ef2956d95c6a2bd37edb292976a0d150e71e31c3211fb3797fc60e21f8d42";
const AUGUST: &str = "be58d998e3dc6454b02b93894e7968a35341957efdb37148ea920abeeee0886d";

#[derive(clap::Args)]
pub struct Args {
    /// Verify the August results and their reference hashes without running a worker.
    #[arg(long, value_name = "STUDY_DIR")]
    check_lock: Option<PathBuf>,
}

fn settings() -> Value {
    json!({
        "catalogs":WIDTHS, "cohorts":["all","incoming"], "methods":METHODS, "timed":TIMED,
        "rehearsal":REHEARSAL, "final":FINAL, "horizon":HORIZON, "links":LINKS, "pool":POOL,
        "terms":TERMS, "rank_constant":CONSTANT, "fusion":[1,1], "exclude_seen":false,
        "k1":K1, "b":B, "min_shared":1, "max_bytes":BUDGET, "threads":1,
        "draws":DRAWS, "seed":SEED, "warmup_pairs":1, "alternating_pairs":6,
    })
}

fn worker() -> Result<PathBuf> {
    crate::artifact("buyer_bm25", &["--release", "--no-default-features"])
}

fn command(bin: &Path, catalog: usize, stage: &str, arg: &str) -> Command {
    let mut cmd = Command::new(bin);
    cmd.env("RAYON_NUM_THREADS", "1")
        .args([INPUTS[catalog], stage, arg]);
    cmd
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Lock {
    protocol_sha256: String,
    worker_sha256: String,
    inputs: Value,
    controls: Value,
    settings: Value,
    rehearsal: [Value; CASES.len()],
}

impl Lock {
    fn rehearse(dir: &Path) -> Result<()> {
        let controls = Controls::read(REHEARSAL, AUGUST)?;
        controls.check_files()?;
        let bin = worker()?;
        let worker_sha256 = digest(&bin)?;
        let copy = dir.join(bin.file_name().context("missing worker name")?);
        fs::copy(&bin, &copy)?;
        let mut rehearsal: [Value; CASES.len()] = Default::default();
        for (w, (catalog, cohort)) in rehearsal.iter_mut().zip(CASES) {
            *w = invoke(&mut command(&bin, catalog, "rehearse", cohort.name()))?;
        }
        let lock = Self {
            protocol_sha256: PLAN.into(),
            worker_sha256,
            inputs: controls.inputs.clone(),
            controls: controls.identity(),
            settings: settings(),
            rehearsal,
        };
        ensure!(digest(&copy)? == lock.worker_sha256 && digest(&bin)? == lock.worker_sha256);
        controls.check_files()?;
        save(&dir.join(LOCK), &json!(lock))
    }

    fn read(dir: &Path) -> Result<Self> {
        let controls = Controls::read(REHEARSAL, AUGUST)?;
        let lock: Self = document(dir.join(LOCK))?;
        let copy = dir.join(format!("buyer_bm25{}", std::env::consts::EXE_SUFFIX));
        if copy.try_exists()? {
            ensure!(digest(&copy)? == lock.worker_sha256, "changed saved worker");
        }
        let published = Path::new(RESULTS).join(LOCK);
        ensure!(
            digest(&published)? == REHEARSED,
            "published rehearsal changed"
        );
        let mut expected: Self = document(published)?;
        // A local release binary can differ. Every one of the six pools
        // and its complete report must still agree before final scoring.
        expected.worker_sha256.clone_from(&lock.worker_sha256);
        ensure!(
            lock == expected
                && lock.protocol_sha256 == PLAN
                && valid_hash(&lock.worker_sha256)
                && lock.inputs == controls.inputs
                && lock.controls == controls.identity()
                && lock.settings == settings(),
            "changed rehearsal settings, inputs or worker"
        );
        for (i, report) in lock.rehearsal.iter().enumerate() {
            controls
                .check_case(i, report)
                .with_context(|| format!("rehearsal case {i}"))?;
        }
        Ok(lock)
    }
}

pub fn run(args: Args) -> Result<()> {
    let dir = if let Some(dir) = args.check_lock {
        dir
    } else {
        let dir = crate::output_dir("buyer-bm25.")?;
        println!("August–September rehearsal: {}", dir.display());
        Lock::rehearse(&dir)?;
        dir
    };
    let lock = Lock::read(&dir)?;
    println!("Verified four windows, 24 pools and four implicit graph and pool pairs.");
    println!(
        "Worker: {} · Lock: {}",
        lock.worker_sha256,
        digest(&dir.join(LOCK))?
    );
    Ok(())
}
