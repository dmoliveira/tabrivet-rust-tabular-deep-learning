//! Hold the fitted model and request API fixed across two native CPU builds.
use super::{Case, DATASETS, Dataset, Encoding, Engine, Plan, RESULTS, digest, document};
use crate::{
    compare::{
        calls::{
            self, Events, Sample, Timing,
            builds::{self, Decision, Workers},
        },
        invoke,
        trials::{SIDES, Trial},
        valid_hash,
    },
    output_dir,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const PROTOCOL: &str = "benchmarks/row-projection-protocol.md";
const PLAN: &str = "e209d8ae667138eba7698438ad37b5b8ce4263bd9dcef764fc1ac9e9dd071048";
const FILE: &str = "native-row-projection.json.gz";
const AUDITED: &str = "86c216365ca1bb763ecf510cd015fbe0a7f76be0350e984fedff9a81eaa8eaa7";
const FORMATS: [&str; 3] = ["dense", "csr", "embeddings"];
const BATCHES: [usize; 2] = [1, 64];

#[derive(clap::Args)]
pub struct Args {
    /// Directory containing row_calls and row_alloc from the previous build.
    #[arg(long, required_unless_present = "archive")]
    previous: Option<PathBuf>,
    /// Complete cargo xtask piecewise run, with or without the external learner.
    #[arg(long, required_unless_present = "archive")]
    piecewise: Option<PathBuf>,
    /// Replay the published results or a local measurement directory.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with_all=["previous","piecewise"])]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Fixture {
    case: Case,
    rows: usize,
    passes: usize,
    matrix_sha256: String,
    content_sha256: String,
    csv_sha256: String,
}

impl Fixture {
    fn files(&self, root: &Path) -> Result<String> {
        ensure!(
            digest(&self.case.inputs(root).join("input.f32"))? == self.matrix_sha256
                && digest(&self.case.folder(root).join("validation.csv"))? == self.csv_sha256,
            "different validation data or predictions for {:?}",
            self.case
        );
        // File metadata order can vary; every process checks the content digest.
        digest(&self.case.model(root))
    }

    fn output(&self, batch: usize, format: &str) -> Value {
        json!({"format":format, "batch":batch, "rows":self.rows,
               "content_sha256":self.content_sha256, "csv_sha256":self.csv_sha256})
    }

    fn requests(&self, batch: usize) -> usize {
        self.rows.div_ceil(batch)
    }
}

fn fixtures() -> Result<Vec<Fixture>> {
    let file = Path::new(RESULTS).join(super::FILE);
    ensure!(
        digest(Path::new(PROTOCOL))? == PLAN && digest(&file)? == super::AUDITED,
        "changed projection plan or piecewise reference"
    );
    let reference: super::Study = document(&file)?;
    let mut fixtures = Vec::new();
    for (dataset, passes) in DATASETS.into_iter().zip([512, 384, 20]) {
        let ex = reference
            .experiments
            .iter()
            .find(|e| e.dataset == dataset)
            .context("missing reference dataset")?;
        for encoding in [Encoding::Scalar, Encoding::Ramp9] {
            let case = Case {
                dataset,
                encoding,
                engine: Engine::TabRivet,
                seed: 42,
            };
            let fit = ex.fit(case)?;
            let data = &ex.designs[&encoding].splits["validation"];
            fixtures.push(Fixture {
                case,
                rows: serde_json::from_value(data["rows"].clone())?,
                passes,
                matrix_sha256: serde_json::from_value(data["matrix_sha256"].clone())?,
                content_sha256: fit
                    .content_sha256
                    .clone()
                    .context("missing content digest")?,
                csv_sha256: fit.exports["validation"].csv_sha256.clone(),
            });
        }
    }
    Ok(fixtures)
}

// Independent output-major SafeTensors calculation. Hash final hidden f32
// values in little-endian validation row order, without batch boundaries.
const HIDDEN: [&str; 6] = [
    "924dd0511683459a519cb16ee8574822ee9c4ce33814b9bf2ab54acd902e3b48",
    "4838c1335d72129979e85ada6edbace4e08308e5bf91ff8cae14565eb8bb9c78",
    "707549f4c832a39d6f02312b5686ceaef7d90824b291aaf463b77cddc8b7b988",
    "e75c62d0915fd5e06480f8724140eb3150ffb4be4e1b5fc2974cf00d385bed5c",
    "2c3a1636cd0da480ac939f84ab34f20e6c9a272a8436b862a5e00192fc7cb59c",
    "336f5e6a54b104ca97fec542a58a029ab4329dec6ee67472dda1eda62647d60d",
];

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Probe {
    output: Value,
    hidden_sha256: String,
    events: Events,
}

impl Probe {
    fn check(&self, expected: &Value, hidden: &str, requests: usize) -> Result<()> {
        let e = &self.events;
        ensure!(
            self.output == *expected && self.hidden_sha256 == hidden,
            "prediction or embedding mismatch for {expected}"
        );
        ensure!(
            e.allocations >= requests as u64
                && e.allocations == e.frees
                && e.allocated_bytes >= e.allocations
                && e.allocated_bytes == e.freed_bytes,
            "invalid allocator totals for {expected}"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    trial: Trial,
    timing: Timing,
    request_sha256: String,
}

// Dense, sparse and cached requests have identical counts and predictions.
// Keep their validated identities with the samples, including warm-ups, so
// moving an equal-length series between workloads cannot change a decision.
fn identity(workers: &Workers<String>, model: &str, output: &Value) -> Result<String> {
    let key = (&workers.calls, &workers.alloc, model, output);
    crate::install::sha256(serde_json::to_vec(&key)?.as_slice())
}

fn label(samples: Vec<Sample>, id: &str) -> Vec<Observation> {
    samples
        .into_iter()
        .map(|s| Observation {
            trial: s.trial,
            timing: s.timing,
            request_sha256: id.to_owned(),
        })
        .collect()
}

fn checked(samples: Vec<Observation>, id: &str) -> Result<Vec<Sample>> {
    samples
        .into_iter()
        .map(|s| {
            ensure!(s.request_sha256 == id, "mismatched timing request");
            Ok(Sample {
                trial: s.trial,
                timing: s.timing,
            })
        })
        .collect()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Workload {
    probes: [Probe; 2],
    throughput: Vec<Observation>,
    latency: Vec<Observation>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Experiment {
    fixture: Fixture,
    model_file_sha256: String,
    workloads: Vec<Workload>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    protocol_sha256: String,
    workers: Workers<String>,
    experiments: Vec<Experiment>,
}

fn schedule() -> impl Iterator<Item = (usize, &'static str)> {
    BATCHES.into_iter().flat_map(|b| FORMATS.map(|f| (b, f)))
}

fn measure(root: &Path, previous: &Path) -> Result<PathBuf> {
    let fixtures = fixtures()?;
    let (programs, workers) = Workers::prepare(previous, ["row_calls", "row_alloc"])?;
    let dir = output_dir("row-projection.")?;
    println!("Saving measurements to {}", dir.display());
    let mut experiments = vec![];
    for (fixture, hidden) in fixtures.into_iter().zip(HIDDEN) {
        let model_file_sha256 = fixture.files(root)?;
        let case = fixture.case;
        let mut workloads = vec![];
        for (batch, format) in schedule() {
            println!(
                "{:?} · {:?} · {batch} · {format}",
                case.dataset, case.encoding
            );
            let command = |path: &Path| {
                let mut cmd = Command::new(path);
                cmd.arg(case.inputs(root)).arg(batch.to_string());
                cmd
            };
            let output = fixture.output(batch, format);
            let probe = |program: &Path| -> Result<Probe> {
                let p: Probe = serde_json::from_value(invoke(command(program).arg(format))?)?;
                p.check(&output, hidden, fixture.requests(batch))?;
                Ok(p)
            };
            let probes = [probe(&programs.alloc[0])?, probe(&programs.alloc[1])?];
            ensure!(probes[0] == probes[1], "allocation change");
            let [throughput, latency] = calls::measure(
                |i| command(&programs.calls[i]),
                &SIDES,
                [format; 2],
                fixture.passes,
                &output,
            )?;
            let id = identity(&workers, &model_file_sha256, &output)?;
            workloads.push(Workload {
                probes,
                throughput: label(throughput, &id),
                latency: label(latency, &id),
            });
        }
        ensure!(fixture.files(root)? == model_file_sha256, "model changed");
        experiments.push(Experiment {
            fixture,
            model_file_sha256,
            workloads,
        });
    }
    ensure!(
        programs.hashes()? == workers,
        "workers changed during measurement"
    );
    builds::save(
        &dir.join(FILE),
        &Study {
            protocol_sha256: PLAN.into(),
            workers,
            experiments,
        },
    )?;
    Ok(dir)
}

pub(in crate::compare) struct Row {
    case: Case,
    pub batch: usize,
    pub rows_per_process: usize,
    pub format: &'static str,
    pub stats: calls::Summary,
    pub events: Events,
}

impl Row {
    pub fn name(&self) -> &'static str {
        match (self.case.dataset, self.case.encoding) {
            (Dataset::Airfoil, Encoding::Scalar) => "Airfoil · Scalar",
            (Dataset::Airfoil, Encoding::Ramp9) => "Airfoil · Ramp 9",
            (Dataset::Abalone, Encoding::Scalar) => "Abalone · Scalar",
            (Dataset::Abalone, Encoding::Ramp9) => "Abalone · Ramp 9",
            (Dataset::Bank, Encoding::Scalar) => "Bank · Scalar",
            (Dataset::Bank, Encoding::Ramp9) => "Bank · Ramp 9",
            _ => unreachable!("validated design"),
        }
    }

    pub fn primary(&self) -> bool {
        self.case.dataset == Dataset::Abalone
            && self.case.encoding == Encoding::Scalar
            && self.batch == 1
            && self.format == "dense"
    }

    pub fn control(&self) -> bool {
        self.format == "embeddings"
    }
}

pub(in crate::compare) fn summaries(dir: &Path) -> Result<Vec<Row>> {
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    study.workers.check()?;
    let fixtures = fixtures()?;
    ensure!(
        study.protocol_sha256 == PLAN
            && study.experiments.len() == fixtures.len()
            && fixtures.len() == HIDDEN.len(),
        "wrong projection study"
    );
    let mut rows = vec![];
    for ((ex, f), hidden) in study.experiments.into_iter().zip(fixtures).zip(HIDDEN) {
        ensure!(
            ex.fixture == f
                && valid_hash(&ex.model_file_sha256)
                && ex.workloads.len() == schedule().count(),
            "wrong model or input"
        );
        for (w, (batch, format)) in ex.workloads.into_iter().zip(schedule()) {
            let [a, b] = w.probes;
            let n = f.requests(batch);
            a.check(&f.output(batch, format), hidden, n)?;
            ensure!(a == b, "changed heap usage or scores");
            let id = identity(&study.workers, &ex.model_file_sha256, &a.output)?;
            let stats = calls::analyze(
                &checked(w.throughput, &id)?,
                &checked(w.latency, &id)?,
                &SIDES,
                n * f.passes,
                [None; 2],
            )
            .with_context(|| format!("{:?} · {batch} · {format}", f.case))?;
            rows.push(Row {
                case: f.case,
                batch,
                rows_per_process: f.rows * f.passes,
                format,
                stats,
                events: a.events,
            });
        }
    }
    Ok(rows)
}

pub(in crate::compare) fn decision(rows: &[Row]) -> Decision {
    Decision::assess(
        20,
        rows.iter()
            .filter(|r| !r.control())
            .map(|r| (r.primary(), &r.stats)),
    )
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => measure(
            &args.piecewise.context("missing --piecewise")?,
            &args.previous.context("missing --previous")?,
        )?,
    };
    let rows = summaries(&dir)?;
    println!("Previous → current · six pairs · time and RAM ↓ · requests/s ↑");
    for r in &rows {
        println!(
            "{} · {} · {} · {}",
            r.name(),
            r.batch,
            r.format,
            builds::role(&r.stats, r.primary(), r.control())
        );
        r.stats.print(SIDES, "request", "requests");
        let e = &r.events;
        println!(
            "  {} calls/process · both passes: {}/{}/{} allocations/resizes/frees · {} bytes",
            r.stats.calls, e.allocations, e.reallocations, e.frees, e.allocated_bytes
        );
        r.stats.print_resolution();
    }
    decision(&rows).print();
    Ok(())
}
