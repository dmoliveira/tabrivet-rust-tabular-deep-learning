//! Retained read-only lists. The worker checks every delivered score;
//! replay rebuilds the maps and ranked CSV from the original validation rows.
mod costs;
mod rows;
#[cfg(test)]
mod tests;

use super::{
    Events, Files, Input, RESULTS, builds, digest, invoke, json_digest, pin, sha256, valid_hash,
};
use anyhow::{Context, Result, ensure};
use rows::Rows;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const PLAN: &str = include_str!("../../../../benchmarks/row-groups-protocol.md");
const HASH: &str = "594049439f5148ccdb312538eb135af8d199948ef89ce66fffad58c8f691db8f";
const WORKER: &str = "cdf7a41dde947bf6e5f9f60907b7a40bdd5565857e4e41240d67d1a9516b2276";
const FILE: &str = "row-groups.json.gz";
const AUDITED: &str = "6ad8bc5f7c2f707c5de871b81d55aceda62a3ba17a0718966e9c3cc17bc2a701";
const BUILD: &str = "088d1b6d7bab7baa425051375500a0f5f5cf8b17fee6a32d89ff49c3ef5cbd6b";

// Mean job, display name, classes, dense channels and nonzeros per row.
// All profiles in this study have a constant number of active channels.
const JOBS: [(usize, &str, usize, usize, usize); 3] = [
    (1, "Spambase", 2, 114, 57),
    (3, "Digits", 10, 128, 62),
    (5, "MSNBC", 17, 103, 9),
];

#[derive(clap::Args)]
pub struct Args {
    /// Root of the original spam, digits and msnbc three-seed tune directories.
    #[arg(long, required_unless_present = "archive")]
    models: Option<PathBuf>,
    /// Inference-only row_groups_alloc executable.
    #[arg(long, required_unless_present = "archive")]
    worker: Option<PathBuf>,
    /// Verify the published comparison or a local run directory without fitting.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with_all=["models","worker"])]
    archive: Option<PathBuf>,
    /// Print every decision, both traversals and the three process peaks.
    #[arg(long, requires="archive", conflicts_with_all=["models","worker"])]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    probes: Vec<Probe>,
    binding: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    worker_sha256: String,
    plan_sha256: String,
    pinned: bool,
    input: Input,
    fitted_sha256: String,
    distinct: Vec<Vec<(usize, f64)>>,
    cases: Vec<Case>,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    batch: usize,
    route: String,
    mapping_sha256: String,
    all: [Vec<Call>; 2],
    grouped: [Vec<Call>; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    scored: usize,
    input_bytes: u64,
    retained_bytes: u64,
    events: Events,
}

impl Study {
    fn analyze(&self, published: bool) -> Result<Value> {
        ensure!(
            self.probes.len() == JOBS.len(),
            "expected three Mean workers"
        );
        let worker = &self.probes[0].worker_sha256;
        let audited = worker.eq_ignore_ascii_case(WORKER);
        ensure!(
            sha256(PLAN.as_bytes())? == HASH
                && sha256(super::PLAN.as_bytes())? == super::HASHES[0]
                && valid_hash(worker)
                && (!published || audited)
                && self.binding == json_digest(&self.probes)?,
            "changed protocol, executable or row-group binding"
        );
        let mut inputs = vec![];
        let mut cases = vec![];
        let (mut calls, mut delivered, mut scored, mut qualified) = (0, 0, 0, 0);
        let mut primary = None;
        for (probe, (index, title, classes, width, active)) in self.probes.iter().zip(JOBS) {
            let x = &probe.input;
            x.check(index, true)?;
            let shape = format!(
                "| {title} | {} | {width} | {} | `{}` |",
                crate::compare::charts::grouped(x.rows as u64),
                x.k,
                probe.fitted_sha256
            );
            ensure!(
                probe.pinned
                    && probe.plan_sha256 == HASH
                    && probe.worker_sha256 == *worker
                    && probe.peak_rss_bytes != Some(0)
                    && probe.cases.len() == 6
                    && PLAN.lines().any(|l| l == shape),
                "wrong {title} layout, worker or memory counter"
            );
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../examples")
                .join(&x.dataset)
                .join("validation.csv");
            ensure!(path.metadata()?.len() <= 1 << 20);
            let csv = fs::read(path)?;
            ensure!(
                sha256(&csv[..])? == x.input_sha256,
                "changed validation file"
            );
            let rows = Rows::read(probe, &csv, classes)?;
            inputs.push(
                json!({"name":title,"input":x,"fitted_sha256":probe.fitted_sha256,
                "hits":rows.hits,"peak_rss_bytes":probe.peak_rss_bytes}),
            );
            for (pair, batch) in probe.cases.as_chunks::<2>().0.iter().zip([32, 512, x.rows]) {
                let g = rows.group(&x.dataset, batch)?;
                for (case, route) in pair.iter().zip(["dense", "csr"]) {
                    ensure!(
                        case.batch == batch
                            && case.route == route
                            && case.mapping_sha256 == g.mapping_sha256,
                        "wrong {title} {route} {batch} schedule or map"
                    );
                    let [first, warm] = case
                        .costs(x, &g.batches, width, active, audited)
                        .with_context(|| format!("{title} {route} {batch}"))?;
                    let pass = warm.qualifies();
                    if x.dataset == "msnbc" && batch == x.rows && route == "csr" {
                        primary = Some(cases.len());
                    }
                    calls += 4 * g.batches.len();
                    delivered += 4 * x.rows;
                    scored +=
                        first.scored.iter().sum::<usize>() + warm.scored.iter().sum::<usize>();
                    qualified += usize::from(pass);
                    let tail = g.batches.last().context("empty validation")?;
                    cases.push(json!({"dataset":x.dataset,"route":route,"batch":batch,
                        "rows":x.rows,"calls":g.batches.len(),"tail":[tail.n,tail.distinct],
                        "grouping":g,"first":first,"warm":warm,"qualified":pass}));
                }
            }
        }
        let main = &cases[primary.context("missing whole-file MSNBC CSR")?];
        Ok(
            json!({"worker_sha256":worker,"inputs":inputs,"cases":cases,"primary":main,
            "qualified":qualified,"primary_passed":main["qualified"],"traversals":4*cases.len(),
            "calls":calls,"delivered":delivered,"scored":scored}),
        )
    }
}

fn collect(models: &Path, worker: &Path) -> Result<PathBuf> {
    let hash = digest(worker)?;
    let mut probes = Vec::new();
    for (i, ..) in JOBS {
        let mut cmd = Files::new(models, i).command(worker);
        let p: Probe = serde_json::from_value(invoke(cmd.arg("--pinned"))?)?;
        ensure!(p.worker_sha256 == hash && p.pinned, "different worker");
        p.input.check(i, true)?;
        probes.push(p);
    }
    ensure!(digest(worker)? == hash, "worker changed during collection");
    let study = Study {
        binding: json_digest(&probes)?,
        probes,
    };
    let dir = crate::output_dir("row-groups.")?;
    builds::save(&dir.join(FILE), &study)?;
    println!("Saved three process reports in {}", dir.display());
    Ok(dir)
}

pub(in crate::compare) fn verified(dir: &Path) -> Result<Value> {
    let study: Study = builds::read_bounded(dir, FILE, AUDITED, 4 << 20)?;
    let published = dir == Path::new(RESULTS);
    let report = study.analyze(published)?;
    if published {
        let receipt = dir.join("row-groups-build.json");
        ensure!(digest(&receipt)? == BUILD, "changed row-group build");
        let build = crate::compare::read_json(&receipt)?;
        ensure!(
            build["worker"] == report["worker_sha256"]
                && build["inputs"]["benchmarks/row-groups-protocol.md"] == HASH
                && build["inputs"]["benchmarks/class-session-protocol.md"] == super::HASHES[0]
                && build["collection"]["archive"] == AUDITED,
            "unmatched row-group build"
        );
    }
    Ok(report)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect(
            args.models.as_deref().context("missing models")?,
            args.worker.as_deref().context("missing worker")?,
        )?,
    };
    let report = verified(&dir)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!(
        "18 comparisons · {} calls · {} lists delivered · {} rows scored",
        report["calls"], report["delivered"], report["scored"]
    );
    let warm = &report["primary"]["warm"];
    for label in ["retained_bytes", "allocated_bytes", "requests"] {
        println!(
            "MSNBC · whole-file CSR · {label} ↓ {} → {}",
            warm[label][0], warm[label][1]
        );
    }
    println!(
        "At least 50% lower on all three measures: {}/18 · primary: {}",
        report["qualified"], report["primary_passed"]
    );
    Ok(())
}
