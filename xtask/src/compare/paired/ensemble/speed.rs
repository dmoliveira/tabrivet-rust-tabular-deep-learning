//! One verification pass over both executables before any clocks start.
//! The same lock identifies the binaries, fits, reference CSVs and every
//! request on both the throughput and individual-call clocks.
mod experiment;
mod references;
mod report;
mod residual_build;
#[cfg(test)]
mod tests;

use super::{
    DATASETS, Dataset, RESULTS, SEEDS, digest, requests::batches, scratch, sha256,
    temperature::Fits,
};
use crate::compare::{
    calls::{self, BoundLedger, Guard, builds, json_digest},
    invoke, save, valid_hash,
};
use anyhow::{Context, Result, ensure};
use experiment::Experiment;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "shared-speed.json.gz";
const AUDITED: &str = "261b60ef886d48b50e524248ce9ed436a6fa02d1c3b08b10d75df458a56ca7f4";
const SIDES: [&str; 2] = ["before", "reuse"];
const PROTOCOL: &str = "35263592ac7452128a93c9ffb7b953f74d5aa53c14a8ea158ad7ecbe236e695c";
const WORKER: &str = "93569a2f12b7978da0c5cfb333391df9eeec322713f24343f56f943dc4855a05";

#[derive(clap::Args)]
pub struct Args {
    /// Root from shared-fixtures containing models.json, fits.json.gz and 42/.
    #[arg(long, required_unless_present = "archive")]
    models: Option<PathBuf>,
    /// Fixture training CLI, used only to export the nine reference files.
    #[arg(long, required_unless_present = "archive")]
    cli: Option<PathBuf>,
    /// Inference-only shared_calls baseline (Before or Generic).
    #[arg(long, required_unless_present = "archive")]
    previous: Option<PathBuf>,
    /// Same worker source built with the candidate (Reuse or Fixed).
    #[arg(long, required_unless_present = "archive")]
    current: Option<PathBuf>,
    /// Check all 110 scoring passes and any heap probes without timing. Write to check/.
    #[arg(long)]
    verify_only: bool,
    /// Verify the published timings or a local run directory without predicting.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS,
        conflicts_with_all=["models","cli","previous","current","verify_only"])]
    archive: Option<PathBuf>,
    /// Include every paired measurement, decision and input identity.
    #[arg(long, requires="archive", conflicts_with_all=["models","cli","previous","current","verify_only"])]
    json: bool,
}

#[derive(Serialize)]
struct Request {
    dataset: Dataset,
    rows: usize,
    route: &'static str,
    batch: usize,
    scaled: bool,
    k: u64,
    passes: usize,
    calls_per_pass: usize,
    csv_sha256: String,
    #[serde(skip)]
    model: usize,
}

impl Request {
    fn command(&self, base: &Path, bin: &Path) -> Command {
        let mut cmd = Command::new(bin);
        cmd.env("RAYON_NUM_THREADS", "1")
            .arg(base.join(self.dataset.key()))
            .arg(self.route)
            .arg(self.batch.to_string())
            .arg(self.k.to_string());
        cmd
    }

    fn expected(&self, models: &Value, workers: &[String; 2]) -> [Value; 2] {
        let m = &models[self.model];
        workers.each_ref().map(|worker| {
            json!({
                "worker_sha256":worker, "source_sha256":WORKER,
                "input":{"content_sha256":m["content_sha256"], "dataset":self.dataset,
                    "input_sha256":m["inputs"]["validation"]["sha256"], "rows":self.rows,
                    "sidecar_sha256":m["sidecar_sha256"],
                    "temperature":m["temperature"]["parameters"]["temperature"]},
                "fitted_sha256":m["fitted_sha256"],"csv_sha256":self.csv_sha256,
                "route":self.route,"batch":self.batch,"scaled":self.scaled,"k":self.k,
                "calls_per_pass":self.calls_per_pass,"passes":self.passes,
            })
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Lock {
    plan: Value,
    workers: [String; 2],
    fits: Fits,
    references: references::Files,
    probes: Vec<[Value; 2]>,
    // Omit the field entirely for the original two-clock archive.
    #[serde(skip_serializing_if = "Option::is_none")]
    heap: Option<Box<scratch::Study>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    lock: Lock,
    binding: String,
    runs: Vec<BoundLedger>,
}

fn plan() -> Result<Value> {
    let file = include_bytes!("../../../../../benchmarks/shared-speed-protocol.md");
    let source = include_bytes!("../../../../../examples/shared_calls.rs");
    ensure!(
        sha256(&file[..])? == PROTOCOL && sha256(&source[..])? == WORKER,
        "changed protocol or common timing source"
    );
    Ok(json!({
        "protocol_sha256":PROTOCOL, "source_sha256":WORKER, "sides":SIDES,
        "revisions":["a20a3341b0e980a239a504b56c36796f98f3678e","088d976a45b494c533dbdd736c732c8e27a1a1c6"],
        "threads":1, "reference_batch":512, "warmup":0, "pairs":6,
        "passes":{"1":64,"32":128}
    }))
}

fn ledger(dir: &Path, i: usize) -> PathBuf {
    dir.join("attempts").join(format!("{i:02}.jsonl"))
}

impl Lock {
    fn check_workers(&self) -> Result<()> {
        let mut ids = self
            .workers
            .iter()
            .chain([&self.fits.cli_sha256])
            .chain(self.heap.iter().flat_map(|h| &h.workers))
            .map(|id| id.to_ascii_lowercase())
            .collect::<Vec<_>>();
        let count = ids.len();
        ids.sort_unstable();
        ids.dedup();
        ensure!(
            ids.len() == count && ids.iter().all(|s| valid_hash(s)),
            "expected distinct CLI and worker binaries"
        );
        Ok(())
    }

    fn record(&self, manifest: &Value, binding: &str) -> Value {
        let mut record = json!({"plan":self.plan, "workers":self.workers, "fixtures":manifest,
            "binding":binding, "probes":self.probes});
        if let Some(heap) = &self.heap {
            record["heap"] = json!(heap);
        }
        record
    }

    fn check(
        &self,
        experiment: Experiment,
        binding: &str,
        local: Option<&Path>,
    ) -> Result<(Value, Vec<Request>)> {
        ensure!(
            self.plan == experiment.plan()?
                && binding == json_digest(self)?
                && self.heap.is_some() == (experiment == Experiment::Residual),
            "changed verification lock"
        );
        self.check_workers()?;
        let manifest = self.fits.check(local, false)?;
        let models = &manifest["models"];
        let work = references::requests(&self.fits, models, &self.references, local)?;
        ensure!(
            work.len() == 55 && work.len() == self.probes.len(),
            "missing or extra verification pair"
        );
        for (request, pair) in work.iter().zip(&self.probes) {
            ensure!(
                request.expected(models, &self.workers) == *pair,
                "wrong request or answer"
            );
        }
        if let Some(dir) = local {
            ensure!(
                fs::read(dir.join("verification.json"))?
                    == serde_json::to_vec_pretty(&self.record(&manifest, binding))?
                    && fs::read_dir(dir.join("attempts"))?.count() == experiment.indices().len(),
                "changed verification file or ledger count"
            );
        }
        Ok((manifest, work))
    }
}

fn collect(
    experiment: Experiment,
    root: &Path,
    cli: &Path,
    bins: [&Path; 2],
    verify_only: bool,
) -> Result<()> {
    ensure!(
        verify_only || cfg!(all(unix, target_pointer_width = "64")),
        "timing requires 64-bit Unix with ps"
    );
    experiment.check_sources()?;
    let base = root.join(SEEDS[0].to_string());
    let hashes = || -> Result<_> { Ok([digest(bins[0])?, digest(bins[1])?]) };
    let mut lock = Lock {
        plan: experiment.plan()?,
        workers: hashes()?,
        fits: Fits::read(root)?,
        references: references::Files::new(),
        probes: vec![],
        heap: None,
    };
    lock.check_workers()?;
    ensure!(
        digest(cli)? == lock.fits.cli_sha256,
        "different fixture CLI"
    );
    let manifest = lock.fits.check(Some(root), false)?;
    let models = &manifest["models"];
    let out = if verify_only {
        let check = root.join("check");
        fs::create_dir(&check)?;
        check
    } else {
        ensure!(
            !root.join(experiment.file()).try_exists()?,
            "collection already exists"
        );
        fs::create_dir(root.join("attempts"))?;
        root.to_owned()
    };
    lock.references = references::export(cli, &base, &out, models)?;
    let work = references::requests(&lock.fits, models, &lock.references, Some(&out))?;
    ensure!(work.len() == 55, "expected 55 preflight requests");
    for (i, request) in work.iter().enumerate() {
        let mut pair = [Value::Null, Value::Null];
        for side in 0..2 {
            pair[side] = invoke(
                request
                    .command(&base, bins[side])
                    .arg(references::mode(request.scaled))
                    .arg(request.passes.to_string())
                    .arg("--verify"),
            )?;
        }
        ensure!(
            pair == request.expected(models, &lock.workers),
            "verification failed at request {i}"
        );
        lock.probes.push(pair);
    }
    if experiment == Experiment::Residual {
        let alloc =
            bins.map(|p| p.with_file_name(format!("shared_alloc{}", std::env::consts::EXE_SUFFIX)));
        lock.heap = Some(Box::new(scratch::measure(
            &base,
            alloc.each_ref().map(|p| p.as_path()),
        )?));
        lock.check_workers()?;
        let heap = lock.heap.as_ref().context("missing allocation probes")?;
        heap.owned_report(&lock.probes)?;
        println!("Verified the owned-only heap layout across all 55 pairs");
    }
    ensure!(
        hashes()? == lock.workers && digest(cli)? == lock.fits.cli_sha256,
        "changed worker"
    );
    let binding = json_digest(&lock)?;
    save(
        &out.join("verification.json"),
        &lock.record(&manifest, &binding),
    )?;
    println!("Verified 9 exports and 110 SDK passes in {}", out.display());
    if verify_only {
        if experiment == Experiment::Residual {
            builds::save(&out.join("lock.json.gz"), &lock)?;
        }
        return Ok(());
    }
    let indices = experiment.indices();
    let mut runs = Vec::with_capacity(indices.len());
    for (i, index) in indices.into_iter().enumerate() {
        let (request, outputs) = (&work[index], &lock.probes[index]);
        let path = ledger(root, i);
        let mode = references::mode(request.scaled);
        println!(
            "{i:02} · {} {mode} {} × {} k={} · throughput then latency",
            request.dataset.key(),
            request.route,
            request.batch,
            request.k
        );
        let clocks = calls::measure_clocks(
            |side| request.command(&base, bins[side]),
            experiment.sides(),
            [mode; 2],
            request.passes,
            outputs.each_ref(),
            Some(Guard::new(&path)?),
            experiment == Experiment::Residual,
        )?;
        let run = BoundLedger::capture(&lock.plan, &binding, outputs, &path, &clocks)?;
        request.replay(experiment, &run, outputs)?;
        runs.push(run);
    }
    ensure!(
        hashes()? == lock.workers && digest(cli)? == lock.fits.cli_sha256,
        "changed worker"
    );
    experiment.check_sources()?;
    builds::save(
        &root.join(experiment.file()),
        &Study {
            lock,
            binding,
            runs,
        },
    )?;
    Ok(())
}

// The hosted job wrote these files separately from the archive. In
// particular, the executable hashes were taken before starting the workers.
fn published(dir: &Path, study: &Study, report: &Value) -> Result<()> {
    let manifests = dir.join("shared-speed");
    for (file, pin) in [
        (
            "common.sha256",
            "8329c094687cd9d99ee3c3377ff4582cf18d909a56a14c7ab532caf998513101",
        ),
        (
            "host.txt",
            "290510b4729f91e7e33dbaa479d0b7fa39c1b6285514c402dffaa0d744fa013d",
        ),
        (
            "inputs.sha256",
            "bd56204ec9cc00d0f2f6402c942ce687d4254da194637f33240b3a78ec559f47",
        ),
        (
            "sources.txt",
            "5e90aa4c1e7d3a6470abcbf8c3f30285840a329512881fe129472a19f184713c",
        ),
        (
            "workers.sha256",
            "eebb46efc873386edcbb895317fe8fb7c006cd9f2e764dbce3c45401ae396566",
        ),
    ] {
        ensure!(digest(&manifests.join(file))? == pin, "changed {file}");
    }
    let lock = &study.lock;
    let workers = format!(
        "{}  target/release/tabrivet\n{}  before/target/release/examples/shared_calls\n{}  reuse/target/release/examples/shared_calls\n",
        lock.fits.cli_sha256, lock.workers[0], lock.workers[1]
    );
    ensure!(
        fs::read_to_string(manifests.join("workers.sha256"))? == workers,
        "wrong hosted binaries"
    );
    let record = lock.record(&report["fixtures"], &study.binding);
    let verification = serde_json::to_vec_pretty(&record)?;
    let mut bytes = serde_json::to_vec_pretty(report)?;
    bytes.push(b'\n');
    ensure!(
        sha256(&verification[..])?
            == "8867b1bfc0bb343882cfa7c309a7fc5f1734c0d0ccd47ed90c858c19e137323e"
            && sha256(&bytes[..])?
                == "9892e38bb0af94d82eb7ce837400cc5830e3db484b6a358232f78156e781527b",
        "hosted verification or timing replay changed"
    );
    Ok(())
}

pub(in crate::compare) fn verified(dir: &Path) -> Result<Value> {
    let study: Study = builds::read_bounded(dir, FILE, AUDITED, 256 << 20)?;
    let local = (dir != Path::new(RESULTS)).then_some(dir);
    let report = study.analyze(Experiment::Reuse, local)?;
    if local.is_none() {
        published(dir, &study, &report)?;
    }
    Ok(report)
}

pub(in crate::compare) fn verified_residual(dir: &Path) -> Result<Value> {
    let experiment = Experiment::Residual;
    if dir == Path::new(RESULTS) {
        return residual_build::replay(dir);
    }
    let study: Study = builds::read_bounded(dir, experiment.file(), "", 256 << 20)?;
    study.analyze(experiment, Some(dir))
}

pub fn run(args: Args) -> Result<()> {
    execute(Experiment::Reuse, args)
}

pub fn residual(args: Args) -> Result<()> {
    execute(Experiment::Residual, args)
}

fn execute(experiment: Experiment, args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(path) => path,
        None => {
            let root = args.models.context("missing fixtures")?;
            collect(
                experiment,
                &root,
                args.cli.as_deref().context("missing CLI")?,
                [
                    args.previous
                        .as_deref()
                        .context("missing baseline worker")?,
                    args.current
                        .as_deref()
                        .context("missing candidate worker")?,
                ],
                args.verify_only,
            )?;
            if args.verify_only {
                return Ok(());
            }
            root
        }
    };
    let report = match experiment {
        Experiment::Reuse => verified(&dir)?,
        Experiment::Residual => verified_residual(&dir)?,
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        report::print(experiment, &report)?;
    }
    Ok(())
}
