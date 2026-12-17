//! Six fresh native CLI processes, each with five fits. The original
//! forecast archive supplies all expected selections and predictions.
mod collect;
mod reference;

use super::{
    super::{
        SEEDS, digest,
        exports::{CSV, SavedRun, model, scores_agree},
        schedule, seeded_text, valid_hash,
    },
    History, K, POLICIES, RESULTS, Table,
};
use crate::{
    compare::{
        atlas::Timing,
        document,
        trials::costs::{check_cost, without_cost},
    },
    install::sha256,
};
use anyhow::{Context, Result, ensure};
use reference::{Reference, Seed};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

const PLAN: &str = "ec2c8974bd86cd5d677c892c43227e640b7cb62ea9fc9ab0a8638756d4a9e400";
const AUDITED: &str = "8a154d055838efb4bbf0b7a2cc7f6322ac75c72879f836f8eb6b9c96477fbfa0";
const FILE: &str = "native-backtest.json";
const COMMANDS: usize = POLICIES.len() * SEEDS.len();

#[derive(clap::Args)]
pub struct Args {
    /// On Unix, discard the whole schedule if a competing build is detected.
    #[arg(long, conflicts_with = "archive")]
    guard_builds: bool,
    /// Check the published or local six-command schedule without fitting.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Print seed scores, CSV sizes, and the separate process and operation costs.
    #[arg(long, requires = "archive", conflicts_with = "guard_builds")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    policy: History,
    seed: u64,
    recipe_sha256: String,
    process: Timing,
    report: Value,
    binding_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    reference_sha256: String,
    cli_sha256: String,
    guarded: bool,
    attempts: Vec<schedule::Attempt<Observation>>,
}

#[derive(Serialize)]
pub(in crate::compare) struct Summary {
    pub policy: History,
    pub seeds: Vec<Seed>,
    pub snapshot_bytes: usize,
    pub split_bytes: usize,
    #[serde(flatten)]
    pub cost: schedule::Medians,
}

#[derive(Serialize)]
pub(in crate::compare) struct Study {
    pub source_bytes: u64,
    pub separate_source_scans: usize,
    pub backtest_source_scans: usize,
    pub separate_source_bytes: u64,
    pub backtest_source_bytes: u64,
    pub guarded: bool,
    pub waits: usize,
    pub discarded_commands: usize,
    pub histories: Vec<Summary>,
    #[serde(skip)]
    pub(in crate::compare::paired) saved: Vec<SavedRun>,
}

impl Observation {
    fn binding(&self, cli: &str) -> Result<String> {
        let bytes = serde_json::to_vec(&(
            PLAN,
            super::AUDITED,
            cli,
            self.policy,
            self.seed,
            &self.recipe_sha256,
            &self.process,
            &self.report,
        ))?;
        sha256(&bytes[..])
    }

    fn check(&self, index: usize, cli: &str, table: &Table, reference: &Reference) -> Result<()> {
        let (policy, seed) = command(index);
        ensure!(
            self.policy == policy
                && self.seed == seed
                && self.recipe_sha256 == sha256(seeded_text(&table.recipe, seed)?.as_bytes())?
                && self.binding(cli)? == self.binding_sha256,
            "changed order, worker, recipe, timing or report at {policy:?} seed {seed}"
        );
        ensure!(
            scores_agree(&without_cost(self.report.clone())?, &reference.expected),
            "forecast export, inputs, model, scores or selection changed at {policy:?} seed {seed}"
        );
        Ok(())
    }
}

fn command(index: usize) -> (History, u64) {
    (POLICIES[index / SEEDS.len()], SEEDS[index % SEEDS.len()])
}

fn verify(dir: &Path, table: &Table, references: Vec<Reference>) -> Result<Study> {
    let file = dir.join(FILE);
    if dir == Path::new(RESULTS) {
        ensure!(
            digest(&file)? == AUDITED,
            "published backtest schedule changed"
        );
    }
    let archive: Archive = document(&file)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PLAN
            && archive.reference_sha256 == super::AUDITED
            && valid_hash(&archive.cli_sha256)
            && references.len() == COMMANDS,
        "changed backtest schedule or reference"
    );
    let kept = schedule::audit(
        &archive.attempts,
        archive.guarded,
        0,
        COMMANDS,
        |j, sample| {
            sample.check(j, &archive.cli_sha256, table, &references[j])?;
            check_cost(&sample.process, &sample.report)?;
            Ok(())
        },
    )?;
    let mut references = references.into_iter();
    let mut histories = vec![];
    let mut saved = vec![];
    for (policy, rows) in POLICIES.into_iter().zip(kept.samples.as_chunks::<3>().0) {
        let cost = schedule::medians(rows.iter().map(|r| (&r.process, &r.report)))?;
        let mut seeds = vec![];
        let mut sizes = None;
        for (row, reference) in rows.iter().zip(&mut references) {
            let bytes = (reference.snapshot_bytes, reference.split_bytes);
            ensure!(*sizes.get_or_insert(bytes) == bytes);
            saved.push(SavedRun {
                report: row.report.clone(),
                csv: reference.csv,
                expected: reference.expected["pooled"].clone(),
            });
            seeds.push(reference.scores);
        }
        let (snapshot_bytes, split_bytes) = sizes.context("missing split bytes")?;
        histories.push(Summary {
            policy,
            seeds,
            snapshot_bytes,
            split_bytes,
            cost,
        });
    }
    // One clock scan, one boundary scan and one write or snapshot pass.
    let source_bytes = fs::metadata("examples/energy/train.csv")?.len();
    let backtest_source_scans = 3;
    let separate_source_scans = backtest_source_scans * K;
    Ok(Study {
        source_bytes,
        separate_source_scans,
        backtest_source_scans,
        separate_source_bytes: source_bytes * separate_source_scans as u64,
        backtest_source_bytes: source_bytes * backtest_source_scans as u64,
        guarded: archive.guarded,
        waits: kept.waits,
        discarded_commands: kept.discarded_commands,
        histories,
        saved,
    })
}

fn reference(table: &Table) -> Result<(super::Report, Vec<Reference>)> {
    ensure!(
        digest(Path::new("benchmarks/backtest-protocol.md"))? == PLAN,
        "changed backtest protocol"
    );
    reference::reconstruct(table)
}

pub(super) fn published(table: &Table) -> Result<(super::Report, Study)> {
    let (report, references) = reference(table)?;
    Ok((report, verify(Path::new(RESULTS), table, references)?))
}

pub fn run(args: Args) -> Result<()> {
    let table = Table::read()?;
    let (_, references) = reference(&table)?;
    let dir = match args.archive {
        Some(path) => path,
        None => collect::run(&table, &references, args.guard_builds)?,
    };
    let study = verify(&dir, &table, references)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&study)?);
    } else {
        println!("30 fits · 30,240 verified forecasts · median of three five-week commands");
        println!(
            "Source scans ↓ {} → {} · logical bytes ↓ {} → {}",
            study.separate_source_scans,
            study.backtest_source_scans,
            study.separate_source_bytes,
            study.backtest_source_bytes
        );
        for h in study.histories {
            let ram = h
                .cost
                .peak_rss_mib
                .map_or_else(|| "unavailable".into(), |mib| format!("{mib:.3} MiB"));
            println!(
                "{:?} · wall ↓ {:.4} s · peak ↓ {ram} · split CSVs {} bytes",
                h.policy, h.cost.wall_seconds, h.split_bytes
            );
            for s in h.seeds {
                println!(
                    "  Seed {} · RMSE ↓ pooled {:.4} Wh · weekly mean {:.4} Wh",
                    s.seed, s.pooled.rmse, s.equal_fold.rmse
                );
            }
        }
    }
    Ok(())
}
