//! Compare the same 55 public SDK workloads, including the last partial
//! batch. Keep the six complete allocation reports for independent replay.
mod counts;
#[cfg(test)]
mod tests;

use super::{DATASETS, Dataset, RESULTS, digest, requests::batches, sha256};
use crate::compare::{
    calls::{Events, builds, json_digest},
    invoke, valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "shared-scratch.json.gz";
const AUDITED: &str = "bd237a48a8dac3bf77e07d10a6d031b3050efcd203c80b8fa40249217e6181cc";
const PLAN: &str = include_str!("../../../../../benchmarks/shared-scratch-protocol.md");
const PROTOCOL: &str = "128ed1b1bafb9d63d8b5a7542ac9b51d92d5b9fd359ae3d072a155f8197b6249";
const WORKERS: [&str; 2] = [
    "0bd6541e0b52e7fb8cd3f221d996885f34c7937de8441539f20887657287754c",
    "4dd2d63c43971f2443ea33892940dbf5f8a7f0ba2935b5b323909dd3a9b845f8",
];
const MANIFESTS: [&str; 2] = [
    "1b1d36755db7ffd9e45d3663507cb088c9b4af8367b6951ee65f7e80450562b2",
    "c6fe9982efee54dc297994028ee141fd6e909cffd25256564f92be1297e4c6f2",
];

#[derive(clap::Args)]
pub struct Args {
    /// Input directory: shared-fixtures/42 for shared-scratch, or the three repurchase fits for shared-categories.
    #[arg(long, required_unless_present = "archive", value_parser = crate::datasets::input_path())]
    pub(super) models: Option<PathBuf>,
    /// Original allocation worker for this study.
    #[arg(long, required_unless_present = "archive")]
    pub(super) previous: Option<PathBuf>,
    /// Same worker built with the candidate and identical flags.
    #[arg(long, required_unless_present = "archive")]
    pub(super) current: Option<PathBuf>,
    /// Verify the published evidence or a local run directory without scoring.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS,
        conflicts_with_all=["models","previous","current"])]
    pub(super) archive: Option<PathBuf>,
    /// Include every pair, its answer digest, and all six process peaks.
    #[arg(long, requires="archive", conflicts_with_all=["models","previous","current"])]
    pub(super) json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Study {
    pub(super) workers: [String; 2],
    probes: [[Probe; 3]; 2],
    binding: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    worker_sha256: String,
    protocol_sha256: String,
    pinned: bool,
    input: Input,
    memory: Memory,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Input {
    dataset: Dataset,
    rows: usize,
    content_sha256: String,
    input_sha256: String,
    #[serde(deserialize_with = "Option::deserialize")]
    sidecar_sha256: Option<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    temperature: Option<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Memory {
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_bytes: Option<u64>,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_mib: Option<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    scaled: bool,
    k: u64,
    route: String,
    batch: usize,
    calls: usize,
    events: Events,
    max_answer_bytes: u64,
    csv_sha256: String,
}

fn pin(dataset: Dataset, file: &str, hash: &str) -> Result<()> {
    let line = format!("{hash}  {}/{file}", dataset.key());
    ensure!(
        PLAN.lines().any(|s| s == line),
        "changed {dataset:?} {file}"
    );
    Ok(())
}

impl Probe {
    fn check(&self, d: Dataset, worker: &str) -> Result<()> {
        let (rows, temperature) = match d {
            Dataset::Airfoil => (307usize, None),
            Dataset::Spam => (425, Some(1.13991230314942)),
            Dataset::Digits => (364, Some(0.9602207766381418)),
        };
        let input = &self.input;
        ensure!(
            self.worker_sha256 == worker
                && self.protocol_sha256 == PROTOCOL
                && input.dataset == d
                && input.rows == rows
                && valid_hash(&input.content_sha256)
                && input.temperature.is_some() == temperature.is_some()
                && input.temperature.is_none_or(|v| (0.25..=4.).contains(&v))
                && input.sidecar_sha256.is_some() == temperature.is_some()
                && input.sidecar_sha256.as_deref().is_none_or(valid_hash),
            "wrong {d:?} probe or inputs"
        );
        pin(d, "validation.csv", &input.input_sha256)?;
        if self.pinned {
            ensure!(input.temperature == temperature, "different temperature");
            pin(d, "model", &input.content_sha256)?;
            if let Some(hash) = &input.sidecar_sha256 {
                pin(d, "temperature.json", hash)?;
            }
        }
        let peak = self.memory.peak_rss_bytes;
        ensure!(
            peak != Some(0)
                && self.memory.peak_rss_mib
                    == peak.map(|b| (b as f64 * 100. / 1_048_576.).round_ties_even() / 100.),
            "inconsistent process peak"
        );
        let layout = WORKERS
            .iter()
            .position(|id| worker.eq_ignore_ascii_case(id));
        let mut cases = self.cases.iter();
        for (scaled, top) in d.answers() {
            let mut answer = None;
            for (route, batch) in batches(top) {
                let c = cases.next().context("missing shared case")?;
                ensure!(
                    c.scaled == scaled
                        && c.k == top
                        && c.route == route
                        && c.batch == batch
                        && c.calls == rows.div_ceil(batch)
                        && valid_hash(&c.csv_sha256)
                        && *answer.get_or_insert(&c.csv_sha256) == &c.csv_sha256,
                    "changed {d:?} route, batch or answer"
                );
                c.check_counts(d, rows, layout)?;
            }
            if self.pinned {
                let mode = if scaled { "scaled" } else { "raw" };
                let suffix = if top > 0 { "-top" } else { "" };
                pin(
                    d,
                    &format!("{mode}{suffix}.csv"),
                    answer.context("missing digest")?,
                )?;
            }
        }
        ensure!(cases.next().is_none(), "extra shared case");
        Ok(())
    }
}

impl Study {
    fn binding(&self) -> Result<String> {
        json_digest(&json!([self.workers, self.probes]))
    }

    // A projection-only experiment must allocate exactly the owned outputs
    // on BOTH sides. Match each allocator process to the timing preflight,
    // including the model/temperature, rather than just comparing the sides.
    pub(super) fn owned_report(&self, timing: &[[Value; 2]]) -> Result<Value> {
        let report = self.analyze(false)?;
        ensure!(report["pinned"] == false, "expected fresh shared fits");
        for (side, probes) in self.probes.iter().enumerate() {
            let mut checks = timing.iter();
            for p in probes {
                let input = serde_json::to_value(&p.input)?;
                for c in &p.cases {
                    let t = &checks.next().context("missing timing preflight")?[side];
                    ensure!(
                        input == t["input"]
                            && t["csv_sha256"] == c.csv_sha256
                            && t["route"] == c.route
                            && t["batch"] == c.batch
                            && t["scaled"] == c.scaled
                            && t["k"] == c.k
                            && t["calls_per_pass"] == c.calls,
                        "heap and clock preflights disagree"
                    );
                    c.check_counts(p.input.dataset, p.input.rows, Some(1))?;
                }
            }
            ensure!(checks.next().is_none(), "extra timing preflight");
        }
        Ok(json!({
            "workers":self.workers, "inputs":report["inputs"], "cases":report["cases"],
            "calls":report["calls"], "rows":report["rows"], "binding":self.binding
        }))
    }

    fn analyze(&self, published: bool) -> Result<Value> {
        let pinned = self.probes[0][0].pinned;
        let audited = self.workers == WORKERS;
        ensure!(
            sha256(PLAN.as_bytes())? == PROTOCOL
                && self.workers.iter().all(|h| valid_hash(h))
                && !self.workers[0].eq_ignore_ascii_case(&self.workers[1])
                && (!published || audited && pinned),
            "incorrect protocol or workers"
        );
        let mut cases = Vec::new();
        let mut inputs = Vec::new();
        let mut primary = None;
        let mut no_increase = true;
        let mut lower = [0_usize; 3];
        let (mut calls, mut rows) = (0, 0);
        for (index, d) in DATASETS.into_iter().enumerate() {
            let pair = self.probes.each_ref().map(|side| &side[index]);
            for (side, report) in pair.iter().enumerate() {
                report.check(d, &self.workers[side])?;
                ensure!(
                    report.pinned == pinned && report.input == pair[0].input,
                    "mismatched serving inputs"
                );
            }
            let n = pair[0].input.rows;
            inputs.push(json!({"input":pair[0].input, "peak_rss_bytes":pair.map(|p| p.memory.peak_rss_bytes)}));
            for (a, b) in pair[0].cases.iter().zip(&pair[1].cases) {
                ensure!(
                    a.csv_sha256 == b.csv_sha256,
                    "answers differ between builds"
                );
                let bytes = [a, b].map(|c| c.events.allocated_bytes);
                let requests = [a, b].map(|c| c.events.allocations + c.events.reallocations);
                let retained = [a, b].map(|c| c.max_answer_bytes);
                for (count, [x, y]) in lower.iter_mut().zip([bytes, requests, retained]) {
                    *count += usize::from(y < x);
                    no_increase &= y <= x;
                }
                if d == Dataset::Spam && a.scaled && a.route == "dense" && a.batch == 1 {
                    primary = Some((
                        cases.len(),
                        bytes[1] <= bytes[0] / 4 && requests[1] <= requests[0] / 4,
                    ));
                }
                calls += a.calls;
                rows += n;
                cases.push(
                    json!({"dataset":d, "scaled":a.scaled, "k":a.k, "route":a.route,
                    "batch":a.batch, "calls":a.calls, "rows":n, "csv_sha256":a.csv_sha256,
                    "allocated_bytes":bytes, "requests":requests, "max_answer_bytes":retained}),
                );
            }
        }
        let (index, enough) = primary.context("missing primary workload")?;
        ensure!(
            self.binding == self.binding()?,
            "changed shared allocation binding"
        );
        Ok(
            json!({"workers":self.workers, "pinned":pinned, "inputs":inputs, "calls":calls, "rows":rows,
            "primary":cases[index], "no_increase":no_increase, "qualified":enough && no_increase,
            "lower":{"allocated_bytes":lower[0],"requests":lower[1],"max_answer_bytes":lower[2]},
            "cases":cases}),
        )
    }
}

pub(super) fn measure(root: &Path, bins: [&Path; 2]) -> Result<Study> {
    let hashes = || -> Result<_> { Ok([digest(bins[0])?, digest(bins[1])?]) };
    let workers = hashes()?;
    ensure!(workers[0] != workers[1], "supply two different executables");
    let run = |bin: &Path| -> Result<_> {
        let [a, b, c] = DATASETS.map(|d| -> Result<Probe> {
            Ok(serde_json::from_value(invoke(
                Command::new(bin)
                    .env("RAYON_NUM_THREADS", "1")
                    .arg(root.join(d.key())),
            )?)?)
        });
        Ok([a?, b?, c?])
    };
    let probes = [run(bins[0])?, run(bins[1])?];
    ensure!(hashes()? == workers, "changed worker");
    let mut study = Study {
        workers,
        probes,
        binding: String::new(),
    };
    study.binding = study.binding()?;
    Ok(study)
}

fn collect(root: &Path, bins: [&Path; 2]) -> Result<PathBuf> {
    let study = measure(root, bins)?;
    study.analyze(false)?;
    let dir = crate::output_dir("shared-scratch.")?;
    builds::save(&dir.join(FILE), &study)?;
    println!("Saved six process reports in {}", dir.display());
    Ok(dir)
}

pub(in crate::compare) fn verified(dir: &Path) -> Result<Value> {
    let study: Study = builds::read_bounded(dir, FILE, AUDITED, 256 << 10)?;
    let published = dir == Path::new(RESULTS);
    if published {
        for (side, id) in ["before", "reuse"].into_iter().enumerate() {
            let path = dir.join(format!("shared-scratch-{id}.json"));
            ensure!(digest(&path)? == MANIFESTS[side], "changed {id} manifest");
            let record: Value = crate::compare::document(path)?;
            ensure!(
                record["worker"] == study.workers[side]
                    && record["inputs"]["benchmarks/shared-scratch-protocol.md"] == PROTOCOL,
                "mismatched {id} manifest"
            );
        }
    }
    study.analyze(published)
}

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(dir) => dir,
        None => collect(
            args.models.as_deref().context("missing models")?,
            [
                args.previous
                    .as_deref()
                    .context("missing original worker")?,
                args.current.as_deref().context("missing new worker")?,
            ],
        )?,
    };
    let report = verified(&root)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let p = &report["primary"];
        println!(
            "{} calls · {} rows per build · {} matched passes",
            report["calls"],
            report["rows"],
            report["cases"].as_array().unwrap().len()
        );
        for metric in ["allocated_bytes", "requests", "max_answer_bytes"] {
            println!(
                "Scaled Spambase · Dense 1 · {metric} ↓ {} → {} · lower in {} passes",
                p[metric][0], p[metric][1], report["lower"][metric]
            );
        }
        println!(
            "No regressions: {} · meets allocation criteria: {}",
            report["no_increase"], report["qualified"]
        );
    }
    Ok(())
}
