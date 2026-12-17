//! Same executable, model and request on both sides. Record all untimed
//! answers before the first clock and check each worker against that lock.
mod published;
mod references;
#[cfg(test)]
mod tests;
mod training;

use super::{RESULTS, digest, sha256};
use crate::compare::{
    calls::{self, BoundLedger, Guard, builds, json_digest},
    class_session::{self, Files, JOBS},
    invoke, save, valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use training::Training;

const FILE: &str = "class-speed.json.gz";
const BUILD: &str = "d54364752ca64964052ced8d93853bba8e6f9f4534affcb45d0e6d1f70f243e5";
const PROTOCOL: &str = "a361e44df7b0e02e13e923511d0fec1d5adb8ac43ebedc2541ce3a750b36d63b";
const SOURCE: &str = "6d1de10146f52189b9f2e32313a184f524fd55d5e226ba6fbeacb05897e843b7";
const INPUTS: &str = "6171ba7cdbca65e1f3a58798437c299947bd30cdb56a3fdae80b9427adff7f5b";
const SIDES: [&str; 2] = ["owned", "session"];
const PLAN: &str = include_str!("../../../../../benchmarks/class-speed-protocol.md");

#[derive(clap::Args)]
pub struct Args {
    /// Three tune folders plus scaled from shared-fixtures --classifiers-only.
    #[arg(long, required_unless_present = "archive")]
    models: Option<PathBuf>,
    /// Training CLI for the sixteen reference exports.
    #[arg(long, required_unless_present = "archive")]
    cli: Option<PathBuf>,
    /// Inference-only class_calls executable, shared by both APIs.
    #[arg(long, required_unless_present = "archive")]
    worker: Option<PathBuf>,
    /// Verify all 160 probes in a new check/ directory without timing.
    #[arg(long)]
    verify_only: bool,
    /// Verify the archive and its original files without running predictions.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS,
        conflicts_with_all=["models","cli","worker","verify_only"])]
    archive: Option<PathBuf>,
    /// Include every workload, paired reading, decision and input identity.
    #[arg(long, requires="archive", conflicts_with_all=["models","cli","worker","verify_only"])]
    json: bool,
}

fn plan() -> Result<Value> {
    ensure!(
        sha256(PLAN.as_bytes())? == PROTOCOL
            && sha256(&include_bytes!("../../../../../examples/class_calls.rs")[..])? == SOURCE
            && sha256(
                &include_bytes!("../../../../../benchmarks/native/class_session/inputs.rs")[..]
            )? == INPUTS,
        "changed protocol or timing sources"
    );
    Ok(json!({
        "protocol_sha256":PROTOCOL, "source_sha256":SOURCE, "inputs_sha256":INPUTS,
        "library_tree":"374036a6ceee737f7c40d4f1463bec2ead43b0f6",
        "threads":1,"sides":SIDES,"reference_batch":512,"warmup":0,"pairs":6,
        "clocks":["outer","individual"],
    }))
}

fn check_sources() -> Result<()> {
    let mut count = 0;
    for line in PLAN.lines() {
        if let Some((pin, path)) = line.split_once("  ")
            && valid_hash(pin)
        {
            ensure!(digest(Path::new(path))? == pin, "changed {path}");
            count += 1;
        }
    }
    ensure!(count == 15, "missing frozen inputs");
    Ok(())
}

#[derive(Serialize)]
struct Request {
    fixture: usize,
    dataset: &'static str,
    mode: &'static str,
    rows: usize,
    k: usize,
    route: &'static str,
    batch: usize,
    passes: usize,
    calls_per_pass: usize,
    buffer_bytes: usize,
}

fn schedule() -> Vec<Request> {
    JOBS.into_iter()
        .enumerate()
        .flat_map(|(fixture, (dataset, mode, rows, k))| {
            class_session::schedule().map(move |(route, batch)| {
                let passes = match batch {
                    1 => 32,
                    32 => 64,
                    512 if mode == "scaled" => 512,
                    512 => 256,
                    _ => unreachable!("fixed batch cap"),
                };
                Request {
                    fixture,
                    dataset,
                    mode,
                    rows,
                    k,
                    route,
                    batch,
                    passes: if dataset == "msnbc" {
                        passes / 32
                    } else {
                        passes
                    },
                    calls_per_pass: rows.div_ceil(batch),
                    buffer_bytes: class_session::buffer_bytes(fixture),
                }
            })
        })
        .collect()
}

impl Request {
    fn command(&self, root: &Path, worker: &Path) -> Command {
        let mut cmd = Files::new(root, self.fixture).command(worker);
        cmd.arg(self.route).arg(self.batch.to_string());
        cmd
    }

    fn expected(&self, manifest: &Value, worker: &str) -> [Value; 2] {
        let m = &manifest["models"][self.fixture];
        SIDES.map(|api| {
            json!({
                "full_sha256":m["full_sha256"], "output":{
                    "api":api,"worker_sha256":worker,"source_sha256":SOURCE,"inputs_sha256":INPUTS,
                    "input":{"dataset":self.dataset, "mode":self.mode, "rows":self.rows, "k":self.k,
                        "input_sha256":m["inputs"]["validation"]["sha256"],
                        "model_sha256":m["model_sha256"], "sidecar_sha256":m["sidecar_sha256"],
                        "top_sha256":m["top_sha256"]},
                    "route":self.route,"batch":self.batch,"calls_per_pass":self.calls_per_pass,
                    "passes":self.passes,"fitted_sha256":m["fitted_sha256"],
                    "buffer_bytes":(api=="session").then_some(self.buffer_bytes)
                }
            })
        })
    }

    fn replay(&self, run: &BoundLedger, pair: &[Value; 2]) -> Result<Value> {
        run.attempts
            .check_outputs(&SIDES, pair.each_ref().map(|v| &v["output"]))?;
        let (summary, guard) = run.attempts.verify(
            &SIDES,
            self.calls_per_pass * self.passes,
            [None, Some(self.buffer_bytes)],
        )?;
        Ok(summary.batch_report(serde_json::to_value(self)?, self.rows * self.passes, guard))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Lock {
    plan: Value,
    worker_sha256: String,
    fits: Training,
    references: references::References,
    probes: Vec<[Value; 2]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    lock: Lock,
    binding: String,
    runs: Vec<BoundLedger>,
}

fn ledger(dir: &Path, i: usize) -> PathBuf {
    dir.join("attempts").join(format!("{i:02}.jsonl"))
}

impl Lock {
    fn check_executables(&self, cli: &Path, worker: &Path) -> Result<()> {
        ensure!(
            digest(cli)? == self.fits.scaled.cli_sha256 && digest(worker)? == self.worker_sha256,
            "changed CLI or timing worker"
        );
        Ok(())
    }

    fn manifest(&self, local: Option<&Path>) -> Result<Value> {
        ensure!(
            self.plan == plan()?
                && valid_hash(&self.worker_sha256)
                && !self
                    .worker_sha256
                    .eq_ignore_ascii_case(&self.fits.scaled.cli_sha256),
            "wrong plan or binaries"
        );
        self.fits.check(local)
    }

    fn record(&self, manifest: &Value, binding: &str) -> Value {
        json!({"plan":self.plan,"worker_sha256":self.worker_sha256,"fixtures":manifest,
            "probes":self.probes,"binding":binding})
    }

    fn verify(&self, binding: &str, work: &[Request], local: Option<&Path>) -> Result<Value> {
        ensure!(
            json_digest(self)? == binding && self.probes.len() == work.len(),
            "invalid lock or verification count"
        );
        let mut manifest = self.manifest(local)?;
        references::check(&self.fits, &self.references, &mut manifest, local)?;
        for (i, (request, pair)) in work.iter().zip(&self.probes).enumerate() {
            ensure!(
                *pair == request.expected(&manifest, &self.worker_sha256),
                "wrong verification pair {i}"
            );
        }
        if let Some(root) = local {
            ensure!(
                fs::read(root.join("verification.json"))?
                    == serde_json::to_vec_pretty(&self.record(&manifest, binding))?,
                "changed verification file"
            );
        }
        Ok(manifest)
    }
}

fn collect(root: &Path, cli: &Path, worker: &Path, verify_only: bool) -> Result<()> {
    ensure!(
        verify_only || cfg!(all(unix, target_pointer_width = "64")),
        "timing requires 64-bit Unix with ps"
    );
    check_sources()?;
    let mut lock = Lock {
        plan: plan()?,
        worker_sha256: digest(worker)?,
        fits: Training::read(root)?,
        references: references::References::new(),
        probes: vec![],
    };
    lock.check_executables(cli, worker)?;
    let mut manifest = lock.manifest(Some(root))?;
    let out = if verify_only {
        let dir = root.join("check");
        fs::create_dir(&dir)?;
        dir
    } else {
        ensure!(!root.join(FILE).try_exists()?, "timings already exist");
        fs::create_dir(root.join("attempts"))?;
        root.to_owned()
    };
    lock.references = references::export(cli, root, &out, &manifest["models"])?;
    references::check(&lock.fits, &lock.references, &mut manifest, Some(&out))?;
    let work = schedule();
    for (i, request) in work.iter().enumerate() {
        let mut pair = [Value::Null, Value::Null];
        for (probe, api) in pair.iter_mut().zip(SIDES) {
            *probe = invoke(
                request
                    .command(root, worker)
                    .arg(api)
                    .arg(request.passes.to_string())
                    .arg("--verify-only"),
            )?;
        }
        ensure!(
            pair == request.expected(&manifest, &lock.worker_sha256),
            "verification failed at {i}"
        );
        lock.probes.push(pair);
    }
    lock.check_executables(cli, worker)?;
    let binding = json_digest(&lock)?;
    save(
        &out.join("verification.json"),
        &lock.record(&manifest, &binding),
    )?;
    println!(
        "Verified 16 reference CSVs and 160 SDK passes in {}",
        out.display()
    );
    if verify_only {
        builds::save(&out.join("lock.json.gz"), &lock)?;
        return Ok(());
    }
    let mut runs = Vec::with_capacity(work.len());
    for (i, (request, pair)) in work.iter().zip(&lock.probes).enumerate() {
        let path = ledger(root, i);
        println!(
            "{i:02} · {} {} {} × {} · k={} · outer then individual",
            request.dataset, request.mode, request.route, request.batch, request.k
        );
        let clocks = calls::measure_recorded(
            || request.command(root, worker),
            &SIDES,
            request.passes,
            pair.each_ref().map(|v| &v["output"]),
            Guard::new(&path)?,
        )?;
        let run = BoundLedger::capture(&lock.plan, &binding, pair, &path, &clocks)?;
        request.replay(&run, pair)?;
        runs.push(run);
    }
    lock.check_executables(cli, worker)?;
    check_sources()?;
    builds::save(
        &root.join(FILE),
        &Study {
            lock,
            binding,
            runs,
        },
    )
}

impl Study {
    fn analyze(&self, local: Option<&Path>) -> Result<Value> {
        let work = schedule();
        ensure!(
            work.len() == 80 && self.runs.len() == work.len(),
            "wrong workload count"
        );
        if let Some(root) = local {
            ensure!(
                fs::read_dir(root.join("attempts"))?.count() == work.len(),
                "wrong ledger count"
            );
        }
        let manifest = self.lock.verify(&self.binding, &work, local)?;
        let mut workloads = Vec::with_capacity(work.len());
        let (mut calls, mut rows) = (0, 0);
        for (i, (request, run)) in work.iter().zip(&self.runs).enumerate() {
            run.check_binding(
                &self.lock.plan,
                &self.binding,
                &self.lock.probes[i],
                local.map(|dir| ledger(dir, i)),
            )?;
            workloads.push(request.replay(run, &self.lock.probes[i])?);
            calls += 12 * request.passes * request.calls_per_pass;
            rows += 12 * request.passes * request.rows;
        }
        ensure!(
            (calls, rows) == (10_442_880, 90_735_984),
            "wrong measured schedule"
        );
        let primary = work
            .iter()
            .position(|w| w.dataset == "msnbc" && w.mode == "mean" && w.route == "row")
            .context("missing primary")?;
        Ok(
            json!({"plan":self.lock.plan, "worker_sha256":self.lock.worker_sha256,
            "binding":self.binding, "fixtures":manifest, "measured_calls_per_clock":calls,
            "measured_rows_per_clock":rows,"decision":calls::batch_decision(&workloads,primary),
            "workloads":workloads}),
        )
    }
}

pub(in crate::compare) fn verified(dir: &Path) -> Result<Value> {
    if dir != Path::new(RESULTS) {
        let study: Study = builds::read_bounded(dir, FILE, "", 256 << 20)?;
        return study.analyze(Some(dir));
    }
    let (study, build) = published::load(dir)?;
    let report = study.analyze(None)?;
    published::check(dir, &build, &study, &report)?;
    Ok(report)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(path) => path,
        None => {
            let root = args.models.context("missing fixture folder")?;
            collect(
                &root,
                args.cli.as_deref().context("missing CLI")?,
                args.worker.as_deref().context("missing worker")?,
                args.verify_only,
            )?;
            if args.verify_only {
                return Ok(());
            }
            root
        }
    };
    let report = verified(&dir)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!("Owned → Session · 6 measured pairs per clock · peak through exit");
    for (i, w) in report["workloads"]
        .as_array()
        .context("workloads")?
        .iter()
        .enumerate()
    {
        println!(
            "{i:02} · {} {} {} × {} · k={} · qualified: {}",
            w["dataset"], w["mode"], w["route"], w["batch"], w["k"], w["qualified"]
        );
        calls::print_batch(w)?;
    }
    println!("MSNBC Mean · Direct 1 · {}", report["decision"]);
    Ok(())
}
