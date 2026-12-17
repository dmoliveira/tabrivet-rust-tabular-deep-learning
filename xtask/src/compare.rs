//! End-to-end comparison driver. Only the optional `trees` executable loads
//! the external reference library; every timing process handles one trial.
#[path = "../../benchmarks/native/archive.rs"]
mod archive;
pub(crate) mod atlas;
pub(crate) mod bundles;
pub(crate) mod buyer_bm25;
#[path = "../../benchmarks/native/buyer_bm25/design.rs"]
mod buyer_design;
mod calls;
pub(crate) mod charts;
pub(crate) mod class_session;
pub(crate) mod confidence;
pub(crate) mod csr_cosine;
pub(crate) mod decay;
pub(crate) mod dense_filter;
pub(crate) mod dining;
pub(crate) mod diversity;
mod fit_trials;
mod fixtures;
pub(crate) mod group_costs;
pub(crate) mod history_speed;
pub(crate) mod hybrid_age;
pub(crate) mod hybrid_stock;
pub(crate) mod inverted_cosine;
pub(crate) mod letter_neighbors;
pub(crate) mod links;
pub(crate) mod live_profiles;
pub(crate) mod neighbor_votes;
pub(crate) mod packed_training;
pub(crate) mod paired;
pub(crate) mod pools;
pub(crate) mod prefix_reports;
mod purchases;
pub(crate) mod quartiles;
pub(crate) mod rank_pairs;
pub(crate) mod rank_session;
pub(crate) mod repeats;
mod report;
pub(crate) mod requests;
mod resample;
pub(crate) mod retail;
pub(crate) mod robust;
mod schedule;
pub(crate) mod search_budget;
pub(crate) mod selected_history;
pub(crate) mod sentiment;
pub(crate) mod shoppers;
pub(crate) mod shuffles;
pub(crate) mod sparse_inputs;
#[path = "../../benchmarks/native/stats.rs"]
mod stats;
pub(crate) mod stopping_replay;
pub(crate) mod story_search;
pub(crate) mod suffix;
pub(crate) mod sweep;
mod text;
pub(crate) mod text_speed;
pub(crate) mod topics;
mod trials;
pub(crate) mod votes;

use anyhow::{Context, Result, ensure};
use archive::document;
use fixtures::Pair;
use flate2::{Compression, write::GzEncoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use stats::Samples;
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const WARMUP: u64 = 50;
const ARCHIVE: &str = "native-response-2026-12-13";

#[derive(clap::Args)]
pub struct Args {
    /// Official XGBoost 3.4.1 shared library. Omit for archived validation scores only.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Limit the benchmark to one of the three tasks.
    #[arg(long, value_parser = ["binary", "multiclass", "regression"])]
    task: Option<String>,
    /// Fit and score without running the timing workers.
    #[arg(long)]
    quality_only: bool,
    /// Score the held-out split as well. Requires fresh fits of both engines.
    #[arg(long, requires = "xgboost", conflicts_with = "reuse")]
    include_test: bool,
    /// Verified pairs directory from an earlier run.
    #[arg(long)]
    reuse: Option<PathBuf>,
    /// Also time a saved Rust response executable.
    #[arg(long, conflicts_with = "quality_only")]
    previous: Option<PathBuf>,
    /// Include the inference-only build.
    #[arg(long, conflicts_with = "quality_only")]
    standalone: bool,
    /// New output directory (default: runs/compare.*).
    #[arg(long)]
    output: Option<PathBuf>,
    /// Hardware label for this run, e.g. "Apple M5 Pro".
    #[arg(long)]
    cpu: Option<String>,
    /// Linux: delegated cgroup v2 parent for one CPU, 64 MiB, no swap per worker.
    #[arg(long, conflicts_with = "quality_only")]
    cgroup: Option<PathBuf>,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=100))]
    trials: u64,
    /// Request sizes and calls per process, e.g. 1x20000 32x5000 512x2000.
    #[arg(long, num_args = 1.., default_value = "1x10000", value_parser = batch)]
    batches: Vec<(u64, u64)>,
}

impl Args {
    fn includes(&self, task: &str) -> bool {
        self.task.as_deref().is_none_or(|t| t == task)
    }
}

fn batch(text: &str) -> Result<(u64, u64), String> {
    if let Some((size, count)) = text.split_once('x')
        && let (Ok(size @ 1..=1024), Ok(count @ 1000..=1_000_000)) = (size.parse(), count.parse())
    {
        return Ok((size, count));
    }
    Err("use BATCHxCALLS with 1–1024 rows and 1000–1000000 calls".into())
}

pub(super) fn digest(path: &Path) -> Result<String> {
    crate::install::sha256(fs::File::open(path).with_context(|| path.display().to_string())?)
}

/// Hash canonical CSV and JSON output without retaining another copy.
#[derive(Default)]
struct DigestWriter(Sha256);

impl Write for DigestWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl DigestWriter {
    fn finish(self) -> String {
        hex::encode(self.0.finalize())
    }
}

fn valid_hash(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| c.is_ascii_hexdigit())
}

fn classifier_recipe(data: &Path, seed: u64) -> Result<String> {
    seeded_recipe(&data.join("classifier.yaml"), seed)
}

fn seeded_recipe(path: &Path, seed: u64) -> Result<String> {
    seeded_text(&fs::read_to_string(path)?, seed)
}

fn seeded_text(text: &str, seed: u64) -> Result<String> {
    ensure!(text.matches("seed: 42").count() == 1, "unexpected recipe");
    Ok(text.replace("seed: 42", &format!("seed: {seed}")))
}

// Six balanced rounds: every ordering once with a historical control,
// AB/BA three times without one.
fn orders(previous: bool) -> impl Iterator<Item = (usize, [usize; 3])> {
    [
        [0, 1, 2],
        [1, 0, 2],
        [2, 0, 1],
        [0, 2, 1],
        [1, 2, 0],
        [2, 1, 0],
    ]
    .into_iter()
    .enumerate()
    .map(move |(round, order)| {
        let methods = if previous {
            order
        } else if round % 2 == 0 {
            [0, 1, 2]
        } else {
            [1, 0, 2]
        };
        (round, methods)
    })
}

fn invoke(cmd: &mut Command) -> Result<Value> {
    let out = cmd.stderr(Stdio::inherit()).output()?;
    ensure!(out.status.success(), "{cmd:?} failed");
    serde_json::from_slice(&out.stdout).with_context(|| format!("invalid JSON from {cmd:?}"))
}

fn read_json(path: &Path) -> Result<Value> {
    document(path)
}

fn save(path: &Path, data: &Value) -> Result<()> {
    let mut out = BufWriter::new(fs::File::create_new(path)?);
    serde_json::to_writer_pretty(&mut out, data)?;
    out.flush()?;
    Ok(())
}

struct Worker {
    name: &'static str,
    bin: PathBuf,
    library: Option<PathBuf>,
}

impl Worker {
    fn trees(path: &Path) -> Result<Self> {
        let library = path
            .canonicalize()
            .with_context(|| path.display().to_string())?;
        ensure!(
            library.is_file(),
            "expected a path to the XGBoost shared library"
        );
        let worker = Self {
            name: "XGBoost",
            library: Some(library),
            bin: crate::artifact(
                "trees",
                &["--release", "-p", "xtask", "--features", "external-xgb"],
            )?,
        };
        let version = invoke(worker.command().arg("version"))?;
        ensure!(
            version == json!([3, 4, 1]),
            "expected XGBoost 3.4.1, got {version}"
        );
        Ok(worker)
    }

    fn rust(name: &'static str, bin: PathBuf) -> Self {
        Self {
            name,
            bin,
            library: None,
        }
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(&self.bin);
        for var in [
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ] {
            cmd.env(var, "1");
        }
        if let Some(lib) = &self.library {
            cmd.arg(lib);
        }
        cmd
    }

    fn trial(
        &self,
        pair: &Pair,
        trial: u64,
        batch: u64,
        calls: u64,
        cgroup: Option<&Path>,
        raw: &mut impl Write,
    ) -> Result<Value> {
        let tree = self.library.is_some();
        let artifact = pair.dir.join(if tree {
            "trees.ubj"
        } else {
            "best.safetensors"
        });
        let mut command = self.command();
        if tree {
            command.arg("time");
        }
        command
            .arg(&artifact)
            .arg(pair.dir.join("input.f32"))
            .args([
                pair.meta["features"].to_string(),
                pair.meta["rows"].to_string(),
                pair.classes.to_string(),
                batch.to_string(),
                WARMUP.to_string(),
                calls.to_string(),
            ]);
        let mut timed = crate::replay::timed(&command, cgroup, 64)?;
        let reply = &mut timed["result"];
        let predictions: Vec<f64> = serde_json::from_value(reply["predictions"].take())?;
        let error = pair.check(tree, &predictions)?;
        let mut data = Samples {
            task: pair.task.into(),
            seed: pair.seed,
            trial,
            batch,
            model: self.name.into(),
            ns: serde_json::from_value(reply["ns"].take())?,
        };
        ensure!(data.ns.len() == calls as usize, "incomplete worker timing");
        serde_json::to_writer(&mut *raw, &data)?;
        raw.write_all(b"\n")?;
        let wall = reply["wall_ns"].as_u64().context("missing wall time")?;
        let load = reply["load_ns"].as_u64().context("missing load time")? as f64 / 1000.;
        let first = reply["first_ns"]
            .as_u64()
            .context("missing first response")? as f64
            / 1000.;
        let mut row = json!({
            "task":pair.task, "seed":pair.seed, "trial":trial, "batch":batch, "model":self.name,
            "selected_round_or_epoch":pair.meta[if tree {"XGBoost"} else {"TabRivet"}],
            "warmup":WARMUP, "calls":calls, "wall_ns":wall, "load_us":load, "first_us":first,
            "model_bytes":artifact.metadata()?.len(), "peak_rss_bytes":timed["peak_rss_bytes"], "max_abs_error":error
        });
        if cgroup.is_some() {
            row["peak_cgroup_bytes"] = timed["cgroup"]["peak_bytes"].clone();
            row["oom"] = timed["cgroup"]["events"]["oom"].clone();
            row["oom_kill"] = timed["cgroup"]["events"]["oom_kill"].clone();
        }
        for (name, value) in data.stats(wall)? {
            row[name] = json!(value);
        }
        Ok(row)
    }
}

fn cpu_name() -> String {
    fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.trim() == "model name")
                .map(|(_, v)| v.trim().to_owned())
        })
        .or_else(|| env::var("PROCESSOR_IDENTIFIER").ok())
        .unwrap_or_else(|| env::consts::ARCH.into())
}

pub fn run(args: Args) -> Result<()> {
    if let Some(dir) = &args.cgroup {
        crate::cgroup::Scope::create(dir, 64)?;
    }
    ensure!(
        args.batches
            .iter()
            .map(|b| b.0)
            .collect::<BTreeSet<_>>()
            .len()
            == args.batches.len(),
        "batch sizes must be distinct"
    );
    let tree = args.xgboost.as_deref().map(Worker::trees).transpose()?;
    if tree.is_none() {
        println!("Using archived XGBoost 3.4.1 validation scores ({ARCHIVE}).");
    }
    let out = if let Some(path) = &args.output {
        fs::create_dir(path)?;
        path.canonicalize()?
    } else {
        crate::output_dir("compare.")?
    };
    println!("Saving results in {}", out.display());
    let pairs = fixtures::prepare(&args, &out, tree.as_ref())?;
    let mut manifest = json!({
        "split":"validation", "platform":env::consts::OS, "architecture":env::consts::ARCH,
        "cpu":args.cpu.unwrap_or_else(cpu_name), "threads":1, "warmup":WARMUP,
        "rustc":String::from_utf8(Command::new("rustc").arg("--version").output()?.stdout)?.trim(),
        "xgboost":"3.4.1", "archived_xgboost":tree.is_none(), "quality_only":args.quality_only,
        "tabrivet_trainer":if args.reuse.is_some() {"reused"} else {"rust"}, "tabrivet_predictor":"rust",
        "pairs":pairs.iter().map(|p| &p.meta).collect::<Vec<_>>(),
    });
    if let Some(worker) = &tree {
        manifest["xgboost_library_sha256"] = json!(digest(worker.library.as_ref().unwrap())?);
        manifest["xgboost_prediction"] = json!("xgb 3.4.2, new DMatrix per request");
    } else {
        manifest["quality_reference"] = json!(ARCHIVE);
    }
    if !args.quality_only {
        if args.cgroup.is_some() {
            manifest["cgroup"] = json!({"limit_bytes":64 << 20,"swap_bytes":0,"cpus":1});
        }
        let mut workers = vec![Worker::rust("TabRivet", crate::build("response", true)?)];
        workers.extend(tree);
        if args.standalone {
            workers.push(Worker::rust(
                "Standalone",
                crate::artifact(
                    "response",
                    &["--profile", "inference", "--no-default-features"],
                )?,
            ));
        }
        if let Some(bin) = args.previous {
            workers.push(Worker::rust("Previous", bin.canonicalize()?));
        }
        let hashes = workers
            .iter()
            .map(|w| Ok((w.name, digest(&w.bin)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        manifest["workers_sha256"] = json!(hashes);
        manifest["trials"] = json!(args.trials);
        manifest["batches"] = json!(args.batches);
        let mut raw = GzEncoder::new(
            BufWriter::new(fs::File::create_new(out.join("samples.jsonl.gz"))?),
            Compression::fast(),
        );
        let mut records = Vec::new();
        for trial in 1..=args.trials {
            for (j, &(batch, calls)) in args.batches.iter().enumerate() {
                println!(
                    "Trial {trial}/{}, batch size {batch}, {calls} calls per process",
                    args.trials
                );
                for (i, pair) in pairs.iter().enumerate() {
                    let offset = (trial as usize - 1 + i + j) % workers.len();
                    for worker in workers.iter().cycle().skip(offset).take(workers.len()) {
                        records.push(
                            worker
                                .trial(pair, trial, batch, calls, args.cgroup.as_deref(), &mut raw)
                                .with_context(|| {
                                    format!(
                                        "{} {} seed {} batch {batch}",
                                        worker.name, pair.task, pair.seed
                                    )
                                })?,
                        );
                    }
                }
            }
        }
        raw.finish()?.flush()?;
        report::timings(&out, &records)?;
    }
    save(&out.join("manifest.json"), &manifest)?;
    if !args.quality_only {
        crate::run(Command::new(crate::artifact("verify", &["--no-default-features"])?).arg(&out))?;
    }
    report::write(&out, &manifest)?;
    println!("Open {}", out.join("report.html").display());
    Ok(())
}
