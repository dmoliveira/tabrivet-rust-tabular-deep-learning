//! Hold fitted models and the request API fixed across two native CPU builds.
use super::{
    Case, DATASETS, Dataset, Encoding, Engine, Plan, RESULTS, digest, document,
    ensemble_inputs::Trio,
};
use crate::{
    compare::{
        calls::{
            self, Events, Sample, Timing,
            builds::{self, Decision, Workers},
        },
        invoke,
        trials::{Metric, SIDES, Trial, metric},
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

const BATCHES: [usize; 2] = [1, 64];

pub(crate) struct Suite {
    name: &'static str,
    protocol: &'static str,
    audited: &'static str,
    workers: [&'static str; 2],
    formats: [&'static str; 3],
    passes: [usize; 3],
    primary: (Dataset, Encoding, usize, &'static str),
    active: usize,
    required: usize,
    ensemble: bool,
}

pub(crate) const PROJECTION: Suite = Suite {
    name: "row-projection",
    protocol: "e209d8ae667138eba7698438ad37b5b8ce4263bd9dcef764fc1ac9e9dd071048",
    audited: "86c216365ca1bb763ecf510cd015fbe0a7f76be0350e984fedff9a81eaa8eaa7",
    workers: ["row_calls", "row_alloc"],
    formats: ["dense", "csr", "embeddings"],
    passes: [512, 384, 20],
    primary: (Dataset::Abalone, Encoding::Scalar, 1, "dense"),
    active: 2,
    required: 20,
    ensemble: false,
};

pub(crate) const ENSEMBLE: Suite = Suite {
    name: "ensemble-inputs",
    protocol: "14b5704d642ed1fa0633b4b1f782542c73adb3838b03e38ae4169f1f248b0f5b",
    audited: "29cd305294c952d690ad43e578f0183d0f0f786b90ca910196f5d6efe94f766d",
    workers: ["ensemble_calls", "ensemble_alloc"],
    formats: ["raw", "dense", "solo"],
    passes: [256, 192, 10],
    primary: (Dataset::Bank, Encoding::Ramp9, 64, "raw"),
    active: 1,
    required: 6,
    ensemble: true,
};

#[derive(clap::Args)]
pub struct Args {
    /// Directory with the previous build's *_calls and *_alloc workers.
    #[arg(long, required_unless_present = "archive")]
    previous: Option<PathBuf>,
    /// Complete cargo xtask piecewise run, with or without the external learner.
    #[arg(long, required_unless_present = "archive")]
    piecewise: Option<PathBuf>,
    /// Replay the published results or a local measurement directory.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with_all=["previous","piecewise"])]
    archive: Option<PathBuf>,
    /// Print paired measurements, heap counters and the adoption decision as JSON.
    #[arg(long, requires = "archive")]
    json: bool,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    trio: Option<Trio>,
}

impl Fixture {
    fn files(&self, root: &Path) -> Result<String> {
        ensure!(
            digest(&self.case.inputs(root).join("input.f32"))? == self.matrix_sha256,
            "different validation matrix for {:?}",
            self.case
        );
        if let Some(trio) = &self.trio {
            return trio.files(root, self.case, self.rows);
        }
        ensure!(
            digest(&self.case.folder(root).join("validation.csv"))? == self.csv_sha256,
            "different validation predictions for {:?}",
            self.case
        );
        // File metadata order can vary; every process checks the content digest.
        digest(&self.case.model(root))
    }

    fn output(&self, batch: usize, format: &str) -> Value {
        if let Some(trio) = &self.trio {
            return trio.output(self.rows, batch, format);
        }
        json!({"format":format, "batch":batch, "rows":self.rows,
               "content_sha256":self.content_sha256, "csv_sha256":self.csv_sha256})
    }

    fn requests(&self, batch: usize) -> usize {
        self.rows.div_ceil(batch)
    }
}

fn fixtures(suite: &Suite) -> Result<Vec<Fixture>> {
    let file = Path::new(RESULTS).join(super::FILE);
    let protocol = format!("benchmarks/{}-protocol.md", suite.name);
    ensure!(
        digest(Path::new(&protocol))? == suite.protocol && digest(&file)? == super::AUDITED,
        "changed inference plan or piecewise reference"
    );
    let reference: super::Study = document(&file)?;
    let mut fixtures = Vec::new();
    for (dataset, passes) in DATASETS.into_iter().zip(suite.passes) {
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
                trio: suite
                    .ensemble
                    .then(|| Trio::new(ex, encoding, fixtures.len()))
                    .transpose()?,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    hidden_sha256: Option<String>,
    events: Events,
}

impl Probe {
    fn check(&self, expected: &Value, hidden: Option<&str>, requests: usize) -> Result<()> {
        let e = &self.events;
        ensure!(
            self.output == *expected && self.hidden_sha256.as_deref() == hidden,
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

impl Suite {
    fn schedule(&self) -> impl Iterator<Item = (usize, &'static str)> {
        BATCHES
            .into_iter()
            .flat_map(|b| self.formats.map(|f| (b, f)))
    }

    fn file(&self) -> String {
        format!("native-{}.json.gz", self.name)
    }

    fn hidden(&self) -> [Option<&'static str>; 6] {
        if self.ensemble {
            [None; 6]
        } else {
            HIDDEN.map(Some)
        }
    }
}

fn measure(suite: &Suite, root: &Path, previous: &Path) -> Result<PathBuf> {
    let fixtures = fixtures(suite)?;
    let (programs, workers) = Workers::prepare(previous, suite.workers)?;
    let dir = output_dir(&format!("{}.", suite.name))?;
    println!("Saving measurements to {}", dir.display());
    let mut experiments = vec![];
    for (fixture, hidden) in fixtures.into_iter().zip(suite.hidden()) {
        let model_file_sha256 = fixture.files(root)?;
        let case = fixture.case;
        let mut workloads = vec![];
        for (batch, format) in suite.schedule() {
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
            ensure!(
                suite.ensemble || probes[0] == probes[1],
                "allocation change"
            );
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
        &dir.join(suite.file()),
        &Study {
            protocol_sha256: suite.protocol.into(),
            workers,
            experiments,
        },
    )?;
    Ok(dir)
}

pub(in crate::compare) struct Row {
    case: Case,
    primary: bool,
    control: bool,
    pub batch: usize,
    pub requests: usize,
    pub rows_per_process: usize,
    pub format: &'static str,
    pub stats: calls::Summary,
    pub events: [Events; 2],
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
        self.primary
    }

    pub fn control(&self) -> bool {
        self.control
    }

    pub fn rows_per_second(&self) -> Metric {
        metric(
            self.stats
                .rounds
                .map(|pair| pair.map(|r| self.rows_per_process as f64 * 1e9 / r.elapsed_ns as f64)),
            true,
        )
    }

    fn report(&self) -> Value {
        let mut metrics = self.stats.report("requests_per_second", 5);
        metrics["rows_per_second"] = json!(self.rows_per_second());
        json!({
            "dataset": self.case.dataset, "encoding": self.case.encoding,
            "format": self.format, "batch": self.batch,
            "primary": self.primary, "control": self.control,
            "rows_per_process": self.rows_per_process, "metrics": metrics,
            "calls_per_probe": self.requests, "heap": self.events, "heap_ok": self.heap_ok(),
        })
    }

    fn heap_ok(&self) -> bool {
        let [a, b] = &self.events;
        let saved = if self.format == "raw" && self.batch > 1 {
            2 * self.requests as u64
        } else {
            0
        };
        a.allocations
            .checked_sub(b.allocations)
            .is_some_and(|n| n >= saved)
            && b.reallocations <= a.reallocations
            && b.allocated_bytes <= a.allocated_bytes
    }
}

impl Suite {
    pub(in crate::compare) fn summaries(&self, dir: &Path) -> Result<Vec<Row>> {
        let study: Study = builds::read(dir, &self.file(), self.audited)?;
        study.workers.check()?;
        let fixtures = fixtures(self)?;
        ensure!(
            study.protocol_sha256 == self.protocol
                && study.experiments.len() == fixtures.len()
                && fixtures.len() == self.hidden().len(),
            "wrong inference study"
        );
        let mut rows = vec![];
        for ((ex, f), hidden) in study
            .experiments
            .into_iter()
            .zip(fixtures)
            .zip(self.hidden())
        {
            ensure!(
                ex.fixture == f
                    && valid_hash(&ex.model_file_sha256)
                    && ex.workloads.len() == self.schedule().count(),
                "wrong model or input"
            );
            for (w, (batch, format)) in ex.workloads.into_iter().zip(self.schedule()) {
                let [a, b] = w.probes;
                let n = f.requests(batch);
                let expected = f.output(batch, format);
                a.check(&expected, hidden, n)?;
                b.check(&expected, hidden, n)?;
                ensure!(self.ensemble || a == b, "changed heap usage or scores");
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
                    primary: (f.case.dataset, f.case.encoding, batch, format) == self.primary,
                    control: !self.formats[..self.active].contains(&format),
                    batch,
                    requests: n,
                    rows_per_process: f.rows * f.passes,
                    format,
                    stats,
                    events: [a.events, b.events],
                });
            }
        }
        Ok(rows)
    }

    pub(in crate::compare) fn decision(&self, rows: &[Row]) -> Decision {
        let mut decision = Decision::assess(
            self.required,
            rows.iter()
                .filter(|r| !r.control())
                .map(|r| (r.primary(), &r.stats)),
        );
        decision.heap_misses = rows.iter().filter(|r| !r.heap_ok()).count();
        decision
    }

    pub fn run(&self, args: Args) -> Result<()> {
        let dir = match args.archive {
            Some(dir) => dir,
            None => measure(
                self,
                &args.piecewise.context("missing --piecewise")?,
                &args.previous.context("missing --previous")?,
            )?,
        };
        let rows = self.summaries(&dir)?;
        if args.json {
            return calls::print_json(
                self.name,
                self.protocol,
                SIDES,
                Some(self.decision(&rows)),
                rows.iter().map(Row::report),
            );
        }
        println!("Previous → current · six pairs · time and RAM ↓ · requests/s and rows/s ↑");
        for r in &rows {
            println!(
                "{} · {} · {} · {}",
                r.name(),
                r.batch,
                r.format,
                builds::role(&r.stats, r.primary(), r.control())
            );
            r.stats.print(SIDES, "request", "requests");
            let rate = r.rows_per_second();
            let (x, y) = (rate.previous, rate.current);
            let [a, b] = r.events.each_ref().map(|e| {
                format!(
                    "{}/{}/{} · {} bytes",
                    e.allocations, e.reallocations, e.frees, e.allocated_bytes
                )
            });
            println!(
                "  {} calls/process · {x:.0} → {y:.0} rows/s · {} calls/probe: {a} → {b} (allocations/resizes/frees)",
                r.stats.calls, r.requests
            );
            r.stats.print_resolution();
        }
        self.decision(&rows).print();
        Ok(())
    }
}
