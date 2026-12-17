//! Six fresh native CLI processes, each with five fits. The original
//! forecast archive supplies all expected selections and predictions.
mod collect;
mod reference;

use super::{
    super::{
        SEEDS, digest,
        exports::{CSV, model},
        seeded_text, valid_hash,
    },
    History, K, POLICIES, RESULTS, Table,
};
use crate::{
    compare::{
        atlas::Timing,
        calls::Guard,
        document,
        report::median,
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
    #[arg(long, requires = "archive")]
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
struct Attempt {
    round: usize,
    histogram: bool,
    waits: usize,
    busy: Vec<String>,
    accepted: bool,
    samples: [Option<Observation>; COMMANDS],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    reference_sha256: String,
    cli_sha256: String,
    guarded: bool,
    attempts: Vec<Attempt>,
}

#[derive(Serialize)]
pub(in crate::compare) struct Summary {
    pub policy: History,
    pub seeds: Vec<Seed>,
    pub snapshot_bytes: usize,
    pub split_bytes: usize,
    pub wall_seconds: f64,
    pub peak_rss_bytes: Option<u64>,
    pub peak_rss_mib: Option<f64>,
    pub elapsed_seconds: f64,
    pub pre_report_peak_bytes: Option<u64>,
    pub pre_report_peak_mib: Option<f64>,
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
            reference::matches(&without_cost(self.report.clone())?, &reference.expected),
            "forecast export, inputs, model, scores or selection changed at {policy:?} seed {seed}"
        );
        Ok(())
    }
}

fn command(index: usize) -> (History, u64) {
    (POLICIES[index / SEEDS.len()], SEEDS[index % SEEDS.len()])
}

fn middle(peaks: [Option<u64>; 3]) -> Option<u64> {
    let [a, b, c] = peaks;
    let mut bytes = [a?, b?, c?];
    bytes.sort_unstable();
    Some(bytes[1])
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
    let mut waits = 0usize;
    let mut discarded_commands = 0;
    for (i, attempt) in archive.attempts.iter().enumerate() {
        let count = attempt.samples.iter().take_while(|x| x.is_some()).count();
        ensure!(
            attempt.round == 0
                && !attempt.histogram
                && attempt.accepted == (i + 1 == archive.attempts.len())
                && attempt.accepted == attempt.busy.is_empty()
                && attempt.busy.iter().all(|name| Guard::detects(name))
                && (archive.guarded || (attempt.accepted && attempt.waits == 0))
                && count > 0
                && attempt.samples[count..].iter().all(Option::is_none)
                && (!attempt.accepted || count == COMMANDS),
            "incomplete command sequence or unjustified retry"
        );
        waits = waits.checked_add(attempt.waits).context("wait overflow")?;
        for (j, sample) in attempt.samples.iter().flatten().enumerate() {
            sample.check(j, &archive.cli_sha256, table, &references[j])?;
            if !attempt.accepted {
                check_cost(&sample.process, &sample.report)?;
            }
        }
        if !attempt.accepted {
            discarded_commands += count;
        }
    }
    let kept = archive.attempts.last().context("missing schedule")?;
    let mut rows = kept.samples.iter().flatten().zip(references);
    let mut histories = vec![];
    for policy in POLICIES {
        let mut wall = [0.; 3];
        let mut elapsed = [0.; 3];
        let mut peaks = [None; 3];
        let mut internal = [None; 3];
        let mut seeds = vec![];
        let mut sizes = None;
        for i in 0..SEEDS.len() {
            let (row, reference) = rows.next().context("missing backtest")?;
            (elapsed[i], internal[i]) = check_cost(&row.process, &row.report)?;
            wall[i] = row.process.wall_seconds;
            peaks[i] = row.process.peak_rss_bytes;
            let bytes = (reference.snapshot_bytes, reference.split_bytes);
            ensure!(*sizes.get_or_insert(bytes) == bytes);
            seeds.push(reference.scores);
        }
        let (snapshot_bytes, split_bytes) = sizes.context("missing split bytes")?;
        let peak_rss_bytes = middle(peaks);
        let pre_report_peak_bytes = middle(internal);
        let mib = |bytes: u64| bytes as f64 / 1_048_576.;
        histories.push(Summary {
            policy,
            seeds,
            snapshot_bytes,
            split_bytes,
            wall_seconds: median(&mut wall),
            peak_rss_bytes,
            peak_rss_mib: peak_rss_bytes.map(mib),
            elapsed_seconds: median(&mut elapsed),
            pre_report_peak_bytes,
            pre_report_peak_mib: pre_report_peak_bytes.map(mib),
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
        waits,
        discarded_commands,
        histories,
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
                .peak_rss_mib
                .map_or_else(|| "unavailable".into(), |mib| format!("{mib:.3} MiB"));
            println!(
                "{:?} · wall ↓ {:.4} s · peak ↓ {ram} · split CSVs {} bytes",
                h.policy, h.wall_seconds, h.split_bytes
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
