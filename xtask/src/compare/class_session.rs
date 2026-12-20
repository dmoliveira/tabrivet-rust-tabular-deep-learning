//! Match full and ranked CSVs before comparing owned results with a
//! per-caller session. Charge construction once, even for short files.
mod counts;
pub(crate) mod groups;
mod layout;
#[cfg(test)]
mod tests;

use super::{
    calls::{Events, builds, json_digest},
    digest, invoke,
    suffix::shortlists,
    valid_hash,
};
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "class-session.json.gz";
const AUDITED: &str = "8ec4958e6910098df589e6692950a080188b922cb06388785f61009534cbbe4d";
const BUILD: &str = "60211ad001d1b6a59e7d0644f1f319915f307e4860fc416afd0ad58c478f0a17";
const WORKER: &str = "37535421de0632791433497b69988877269ea0a73d2204140effb97000fbc6e1";
const PLAN: &str = include_str!("../../../benchmarks/class-session-protocol.md");
const SHARED: &str = include_str!("../../../benchmarks/shared-scratch-protocol.md");
const HASHES: [&str; 2] = [
    "753d4e989d51e04b9d161ba7654ac4c5bdb4accd5fed68d08c9d3a02349c9abe",
    "128ed1b1bafb9d63d8b5a7542ac9b51d92d5b9fd359ae3d072a155f8197b6249",
];
pub(super) const JOBS: [(&str, &str, usize, usize); 8] = [
    ("spam", "solo", 875, 1),
    ("spam", "mean", 875, 1),
    ("digits", "solo", 769, 3),
    ("digits", "mean", 769, 3),
    ("msnbc", "solo", 37_053, 3),
    ("msnbc", "mean", 37_053, 3),
    ("spam", "scaled", 425, 1),
    ("digits", "scaled", 364, 3),
];

#[derive(clap::Args)]
pub struct Args {
    /// Three tune directories named spam, digits and msnbc, plus scaled from shared-fixtures.
    #[arg(long, required_unless_present = "archive")]
    models: Option<PathBuf>,
    /// One inference-only class_alloc executable.
    #[arg(long, required_unless_present = "archive")]
    worker: Option<PathBuf>,
    /// Require the original models, sidecars and exact before-session exports.
    #[arg(long, requires = "models")]
    pinned: bool,
    /// Verify the published archive (also replays MSNBC) or a local run directory.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with_all=["models","worker","pinned"])]
    archive: Option<PathBuf>,
    /// Print every comparison, both-API process peaks and any replayed validation scores.
    #[arg(long, requires="archive", conflicts_with_all=["models","worker","pinned"])]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    // Deserialize the eight large records on the heap: debug Serde can
    // copy an inline array through enough frames to overflow a 1 MiB stack.
    probes: Vec<Probe>,
    binding: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    worker_sha256: String,
    plan_sha256: [String; 2],
    pinned: bool,
    input: Input,
    inline_bytes: usize,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_bytes: Option<u64>,
    cases: [Case; 10],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    dataset: String,
    mode: String,
    rows: usize,
    k: usize,
    input_sha256: String,
    model_sha256: Vec<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    sidecar_sha256: Option<String>,
    full_sha256: String,
    top_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    route: String,
    batch: usize,
    calls: usize,
    buffer_bytes: u64,
    setup: Events,
    drop: Events,
    owned: [Events; 2],
    session: [Events; 2],
}

fn pin(plan: &str, dataset: &str, file: &str, hash: &str) -> Result<()> {
    let line = format!("{hash}  {dataset}/{file}");
    ensure!(plan.lines().any(|s| s == line), "changed {dataset}/{file}");
    Ok(())
}

pub(super) fn section_pin(file: &str, hash: &str) -> Result<()> {
    pin(PLAN, "msnbc", file, hash)
}

impl Input {
    fn check(&self, index: usize, pinned: bool) -> Result<()> {
        let (name, mode, rows, k) = JOBS[index];
        let scaled = mode == "scaled";
        ensure!(
            self.dataset == name
                && self.mode == mode
                && self.rows == rows
                && self.k == k
                && self.model_sha256.len() == if mode == "mean" { 3 } else { 1 }
                && self
                    .model_sha256
                    .iter()
                    .enumerate()
                    .all(|(i, h)| valid_hash(h)
                        && !self.model_sha256[..i]
                            .iter()
                            .any(|a| a.eq_ignore_ascii_case(h)))
                && self.sidecar_sha256.is_some() == scaled
                && self.sidecar_sha256.as_deref().is_none_or(valid_hash)
                && valid_hash(&self.full_sha256)
                && valid_hash(&self.top_sha256)
                && !self.full_sha256.eq_ignore_ascii_case(&self.top_sha256),
            "invalid {name} {mode} identity"
        );
        let plan = if scaled { SHARED } else { PLAN };
        pin(plan, name, "validation.csv", &self.input_sha256)?;
        if pinned {
            if let Some(t) = &self.sidecar_sha256 {
                pin(plan, name, "model", &self.model_sha256[0])?;
                pin(plan, name, "temperature.json", t)?;
            } else {
                for (seed, h) in ["42", "7", "123"].into_iter().zip(&self.model_sha256) {
                    pin(plan, name, seed, h)?;
                }
            }
            pin(plan, name, &format!("{mode}.csv"), &self.full_sha256)?;
            pin(plan, name, &format!("{mode}-top.csv"), &self.top_sha256)?;
        }
        Ok(())
    }
}

pub(super) fn schedule() -> impl Iterator<Item = (&'static str, usize)> {
    std::iter::once(("row", 1)).chain(
        [1, 32, 512]
            .into_iter()
            .flat_map(|n| ["rows", "dense", "csr"].map(|r| (r, n))),
    )
}

impl Study {
    fn analyze(&self, published: bool) -> Result<Value> {
        ensure!(self.probes.len() == JOBS.len(), "expected eight fixtures");
        let first = &self.probes[0];
        let audited = first.worker_sha256.eq_ignore_ascii_case(WORKER);
        ensure!(
            [sha256(PLAN.as_bytes())?, sha256(SHARED.as_bytes())?] == HASHES
                && valid_hash(&first.worker_sha256)
                && (!published || first.pinned && audited)
                && (!audited || first.inline_bytes == 280)
                && self.binding == json_digest(&self.probes)?,
            "changed class session protocol, worker or binding"
        );
        let mut inputs = Vec::new();
        let mut cases = Vec::new();
        let mut primary = None;
        let mut lower = [0; 2];
        let (mut quiet, mut no_increase) = (true, true);
        let (mut calls, mut rows, mut scores) = (0, 0, 0);
        for (i, p) in self.probes.iter().enumerate() {
            let x = &p.input;
            x.check(i, p.pinned)?;
            ensure!(
                p.pinned == first.pinned
                    && p.plan_sha256 == HASHES
                    && p.worker_sha256 == first.worker_sha256
                    && p.inline_bytes == first.inline_bytes
                    && p.inline_bytes > 0
                    && p.inline_bytes.is_multiple_of(8)
                    && p.peak_rss_bytes != Some(0),
                "mismatched build or memory counter"
            );
            if x.mode == "mean" {
                ensure!(
                    x.model_sha256[0] == self.probes[i - 1].input.model_sha256[0],
                    "different first member"
                );
            }
            let initial = &p.cases[0];
            inputs.push(json!({"input":x,"peak_rss_bytes":p.peak_rss_bytes,
                "setup":initial.setup,"buffer_bytes":initial.buffer_bytes}));
            for (c, (route, batch)) in p.cases.iter().zip(schedule()) {
                ensure!(
                    c.route == route
                        && c.batch == batch
                        && c.calls == x.rows.div_ceil(batch)
                        && c.buffer_bytes == initial.buffer_bytes
                        && c.setup == initial.setup
                        && c.drop == initial.drop,
                    "changed request order, calls or setup"
                );
                let [bytes, requests] = c.checked_costs(x)?;
                if audited {
                    layout::check(x, c)?;
                }
                let idle = c.session == [Events::default(); 2];
                quiet &= idle;
                for (count, [a, b]) in lower.iter_mut().zip([bytes, requests]) {
                    *count += usize::from(b < a);
                    no_increase &= b <= a;
                }
                if x.dataset == "msnbc" && x.mode == "mean" && route == "row" {
                    primary = Some((
                        cases.len(),
                        bytes[1] <= bytes[0] / 20 && requests[1] <= requests[0] / 20,
                    ));
                }
                cases.push(json!({"dataset":x.dataset,"mode":x.mode,"rows":x.rows,
                    "k":x.k,"route":route,"batch":batch,"calls":c.calls,
                    "allocated_bytes":bytes,"requests":requests,"quiet":idle,
                    "buffer_bytes":c.buffer_bytes}));
                calls += c.calls;
                rows += x.rows;
                scores += x.rows * x.k;
            }
        }
        let (index, enough) = primary.context("missing primary")?;
        Ok(json!({
            "pinned":first.pinned, "worker_sha256":first.worker_sha256, "inline_bytes":first.inline_bytes,
            "calls":calls, "rows":rows, "scores":scores, "inputs":inputs, "cases":cases, "primary":cases[index],
            "lower":{"allocated_bytes":lower[0],"requests":lower[1]},
            "quiet":quiet,"no_increase":no_increase,"primary_passed":enough,
            "qualified":enough && no_increase && quiet,
        }))
    }
}

pub(super) struct Files {
    pub input: PathBuf,
    pub models: Vec<PathBuf>,
    pub temperature: Option<PathBuf>,
}

impl Files {
    pub fn new(root: &Path, index: usize) -> Self {
        let (name, mode, _, _) = JOBS[index];
        if mode == "scaled" {
            let dir = root.join("scaled/42").join(name);
            return Self {
                input: dir.join("validation.csv"),
                models: vec![dir.join("shared/best.safetensors")],
                temperature: Some(dir.join("shared/temperature.json")),
            };
        }
        let count = if mode == "solo" { 1 } else { 3 };
        let models = super::paired::SEEDS[..count]
            .iter()
            .map(|seed| {
                root.join(name)
                    .join(format!("trial-001/seed-{seed}/best.safetensors"))
            })
            .collect();
        Self {
            input: Path::new("examples").join(name).join("validation.csv"),
            models,
            temperature: None,
        }
    }

    pub fn command(&self, worker: &Path) -> Command {
        let mut cmd = Command::new(worker);
        cmd.env("RAYON_NUM_THREADS", "1").arg(&self.input);
        for model in &self.models {
            cmd.arg("--model").arg(model);
        }
        if let Some(sidecar) = &self.temperature {
            cmd.arg("--temperature").arg(sidecar);
        }
        cmd
    }
}

pub(super) fn buffer_bytes(index: usize) -> usize {
    let (dataset, mode, _, k) = JOBS[index];
    layout::buffer_bytes(dataset, mode, k)
}

fn collect(root: &Path, worker: &Path, pinned: bool) -> Result<PathBuf> {
    let hash = digest(worker)?;
    let mut probes = Vec::with_capacity(JOBS.len());
    for i in 0..JOBS.len() {
        let mut cmd = Files::new(root, i).command(worker);
        if pinned {
            cmd.arg("--pinned");
        }
        let probe: Probe = serde_json::from_value(invoke(&mut cmd)?)?;
        ensure!(
            probe.worker_sha256 == hash && probe.pinned == pinned,
            "different worker"
        );
        probe.input.check(i, pinned)?;
        probes.push(probe);
    }
    ensure!(hash == digest(worker)?, "worker changed during collection");
    let study = Study {
        binding: json_digest(&probes)?,
        probes,
    };
    let dir = crate::output_dir("class-session.")?;
    builds::save(&dir.join(FILE), &study)?;
    println!("Saved eight process reports in {}", dir.display());
    Ok(dir)
}

pub(super) fn verified(dir: &Path) -> Result<Value> {
    let study: Study = builds::read_bounded(dir, FILE, AUDITED, 256 << 10)?;
    let published = dir == Path::new(RESULTS);
    let report = study.analyze(published)?;
    if published {
        let path = dir.join("class-session-build.json");
        ensure!(digest(&path)? == BUILD, "changed class session build");
        let build = super::read_json(&path)?;
        ensure!(
            build["worker"] == study.probes[0].worker_sha256
                && build["inputs"]["benchmarks/class-session-protocol.md"] == HASHES[0]
                && build["inputs"]["benchmarks/shared-scratch-protocol.md"] == HASHES[1]
                && build["collection"]["archive"] == AUDITED,
            "unmatched class session build"
        );
    }
    Ok(report)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(path) => path,
        None => collect(
            args.models.as_deref().context("missing models")?,
            args.worker.as_deref().context("missing worker")?,
            args.pinned,
        )?,
    };
    let mut report = verified(&dir)?;
    let validation = (dir == Path::new(RESULTS))
        .then(|| shortlists::replay(&dir))
        .transpose()?;
    if args.json {
        if let Some(results) = validation {
            report["validation"] = serde_json::to_value(results)?;
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    let primary = &report["primary"];
    println!(
        "80 comparisons · {} calls · {} rows per pass and API",
        report["calls"], report["rows"]
    );
    for field in ["allocated_bytes", "requests"] {
        println!(
            "MSNBC Mean · Direct · {field} ↓ {} → {} including setup · lower in {}/80",
            primary[field][0], primary[field][1], report["lower"][field]
        );
    }
    println!(
        "Zero session requests after setup: {} · qualified: {}",
        report["quiet"], report["qualified"]
    );
    if let Some(results) = validation {
        results.print();
    }
    Ok(())
}
