//! Classifier CSV costs. Compare identical checkpoints, rows and operations.
//! Replay reconstructs the reference from the frozen prediction archive.
mod measure;
mod replay;
#[cfg(test)]
mod tests;
mod validation;

use super::{Dataset, RESULTS, Study, digest, document, exports, service, sha256};
use crate::compare::{
    atlas::Timing,
    calls::{Events, builds},
    fixtures,
    paired::fit::Plan,
    trials::{SIDES, costs},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};
pub(in crate::compare) use validation::DigitLists;

const FILE: &str = "ensemble-csv.json.gz";
const PROTOCOL: &str = "9fcdd9b6b5fbdcd499813a8bcc37f0a6ed48afabf685b2f996ab4af58421e74b";
const PROBE: &str = "80f2278b11635a22b1c68f3b7dc9f30f5a7f7e26621e539bd344cf3d9ac73a1f";
const AUDITED: &str = "288021b8f639f6f7838a02c9ed3c3733cd25c96f02b82686a78bf50ae3f96973";

#[derive(clap::Args)]
pub struct Args {
    /// Shared study run containing the original independent models.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    models: Option<PathBuf>,
    /// Directory containing the control tabrivet and ensemble_csv_alloc.
    #[arg(long, requires = "models", required_unless_present = "archive")]
    previous: Option<PathBuf>,
    /// Directory containing both candidate programs, built with the same flags.
    #[arg(long, requires = "models", required_unless_present = "archive")]
    current: Option<PathBuf>,
    /// Verify the published evidence or a local run without any binaries.
    #[arg(long, num_args = 0..=1, default_missing_value = RESULTS)]
    archive: Option<PathBuf>,
    /// Include paired differences, raw costs, counters and outcome flags.
    #[arg(long, requires = "archive", conflicts_with_all = ["models", "previous", "current"])]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    protocol_sha256: String,
    reference_sha256: String,
    probe_sha256: String,
    workers: builds::Workers<String>,
    workloads: Vec<Workload>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Workload {
    job: Job,
    probes: [Probe; 2],
    attempts: Vec<Attempt>,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
struct Job {
    dataset: Dataset,
    copies: usize,
    mode: String,
    export: bool,
    rows: usize,
    input_sha256: String,
    member_sha256: Vec<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    input_sha256: String,
    member_sha256: Vec<String>,
    batch_size: usize,
    stream: bool,
    events: Events,
    result: Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attempt {
    round: usize,
    histogram: bool,
    waits: usize,
    busy: Vec<String>,
    accepted: bool,
    samples: [Option<Sample>; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    serial: usize,
    side: String,
    request_sha256: String,
    process: Timing,
    report: Value,
}

struct Reference {
    job: Job,
    models: Vec<PathBuf>,
    result: Value,
}

struct Inputs {
    jobs: Vec<Reference>,
    examples: validation::Examples,
}

// Use exported labels even for the single-member control, whose winner is
// chosen in logit space. Only log loss floors the true-class probability.
fn summary(labels: &[f32], csv: &[u8], classes: usize, copies: usize) -> Result<Value> {
    let values = exports::predictions(csv, labels.len(), classes)?;
    let mut actual = vec![0usize; classes];
    let mut predicted = vec![0usize; classes];
    let mut hits = vec![0usize; classes];
    let mut loss = 0.;
    for _ in 0..copies {
        for (&y, row) in labels.iter().zip(values.chunks_exact(classes + 1)) {
            let (y, best) = (y as usize, row[0] as usize);
            ensure!(y < classes && best < classes);
            actual[y] += 1;
            predicted[best] += 1;
            hits[y] += usize::from(y == best);
            loss -= row[y + 1].max(1e-15).ln();
        }
    }
    let rows = labels.len() * copies;
    let f1 = (0..classes)
        .map(|i| 2. * hits[i] as f64 / (actual[i] + predicted[i]).max(1) as f64)
        .sum::<f64>();
    Ok(
        json!({"rows":rows, "metrics":{"kind":"classification", "rows":rows,
        "log_loss":loss / rows as f64, "accuracy":hits.iter().sum::<usize>() as f64 / rows as f64,
        "macro_f1":f1 / classes as f64}}),
    )
}

fn references(repo: &Path) -> Result<Inputs> {
    let base = repo.join(RESULTS);
    let manifest = base.join(super::FILE);
    ensure!(
        digest(&manifest)? == super::AUDITED
            && digest(&repo.join("benchmarks/ensemble-csv-protocol.md"))? == PROTOCOL
            && digest(&repo.join("benchmarks/native/ensemble_csv_alloc.rs"))? == PROBE,
        "changed CSV protocol, probe or reference"
    );
    let study: Study = document(manifest)?;
    let mut reader = exports::Reader::open(&base.join(super::TRACE), &study.trace_sha256)?;
    let mut jobs = vec![];
    let mut examples = validation::Examples::default();
    for case in &study.cases {
        let csvs = case.read_split(&mut reader, "validation", None)?;
        // Advance over the held-out exports. They never enter a measured call.
        case.read_split(&mut reader, "test", None)?;
        let ex = &case.independent;
        let dataset = ex.dataset;
        if dataset == Dataset::Airfoil {
            continue;
        }
        let raw = fs::read(repo.join(dataset.source()).join("validation.csv"))?;
        let y = fixtures::labels(&raw, dataset.target())?;
        let split = &ex.design.splits["validation"];
        ensure!(sha256(&raw[..])? == split.csv_sha256 && y.len() == split.rows);
        examples.add(dataset, &raw, &y, &csvs)?;
        for (mode, copies) in [
            ("resident", 1),
            ("resident", 32),
            ("stream", 1),
            ("solo", 1),
        ] {
            let n = if mode == "solo" { 1 } else { 3 };
            let fits = &ex.fits[..n];
            let output = &csvs[if n == 1 { "S" } else { "I" }];
            let rows = split.rows * copies;
            let job = Job {
                dataset,
                copies,
                mode: mode.into(),
                export: false,
                rows,
                input_sha256: service::repeated_digest(&raw, copies)?,
                member_sha256: fits
                    .iter()
                    .map(|f| f.content_sha256.clone().context("missing model digest"))
                    .collect::<Result<_>>()?,
            };
            for export in [false, true] {
                let result = if export {
                    json!({"rows":rows, "csv_sha256":service::repeated_digest(output, copies)?})
                } else {
                    summary(&y, output, dataset.classes(), copies)?
                };
                jobs.push(Reference {
                    job: Job {
                        export,
                        ..job.clone()
                    },
                    models: fits.iter().map(|f| f.case.model(Path::new(""))).collect(),
                    result,
                });
            }
        }
    }
    reader.finish()?;
    ensure!(jobs.len() == 16);
    Ok(Inputs { jobs, examples })
}

fn replay(root: &Path, inputs: Inputs) -> Result<(Value, DigitLists)> {
    let archive: Archive = builds::read(root, FILE, AUDITED)?;
    let mut report = archive.verify(&inputs.jobs, (root != Path::new(RESULTS)).then_some(root))?;
    report["examples"] = inputs.examples.report;
    Ok((report, inputs.examples.digits))
}

pub(in crate::compare) fn verified(root: &Path) -> Result<(Value, DigitLists)> {
    replay(root, references(Path::new("."))?)
}

pub fn run(args: Args) -> Result<()> {
    let inputs = references(Path::new("."))?;
    let root = match args.archive {
        Some(dir) => dir,
        None => measure::collect(
            &inputs.jobs,
            &args.models.context("missing --models")?,
            [
                &args.previous.context("missing --previous")?,
                &args.current.context("missing --current")?,
            ],
        )?,
    };
    let (report, _) = replay(&root, inputs)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!("Previous → current · requests, allocated bytes, time and peak RAM ↓");
    for w in report["workloads"].as_array().unwrap() {
        let j = &w["job"];
        println!(
            "{} ×{} · {} · {} · requests {} → {} · bytes {} → {}",
            j["dataset"].as_str().unwrap(),
            j["copies"],
            j["mode"].as_str().unwrap(),
            if j["export"] == true {
                "export"
            } else {
                "summary"
            },
            w["requests"][0],
            w["requests"][1],
            w["allocated_bytes"][0],
            w["allocated_bytes"][1]
        );
        costs::print_costs(w);
        println!(
            "Paired operation change {:+.2}% · speedup {} · time flag {} · RAM flag {}",
            w["paired_percent"].as_f64().unwrap(),
            w["faster"],
            w["time_flag"],
            w["peak_flag"]
        );
    }
    println!("All heap and correctness criteria met: {}", report["adopt"]);
    Ok(())
}
