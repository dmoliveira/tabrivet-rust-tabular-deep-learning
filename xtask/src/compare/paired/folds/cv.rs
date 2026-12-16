//! Time one grouped cross-validation command per seed. Verify the saved
//! checkpoints and export outer predictions only after the timers stop.
pub(crate) mod equal;
mod jobs;
mod metrics;
pub(crate) mod min_delta;
pub(crate) mod out_of_fold;
mod replay;

use super::{
    super::{SEEDS, Worker, digest, fixtures, invoke, read_json, records, save, seeded_text},
    K, RESULTS, SEED, SOURCES, Source, Table,
};
use crate::{compare::atlas, install::sha256};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const PLAN: &str = "38556c9814199c132d216d244eb86fb84aa9690b271cffe168ca5d8821135cc0";
const AUDITED: &str = "b0e0e0df70f47f1d791ce362d1070a9c3d9be396f172786d862539b125f736b3";
const FILE: &str = "native-cross-validation.json";
const TRACE: &str = "cross-validation.jsonl.gz";
const SELECTION: [&str; 3] = [
    "6efe1689856e3d30b3d708db6f67edf909cf44e1ae515c7a96383a3b859132ee",
    "93ae136f0bebf6e448dcb86e9a7f4443c29a175f524df0d7f4750f9484a418e5",
    "bdaea4139ee6c0acb6a8093519dad68dcf98d8597517084bbd62202627f108e3",
];

#[derive(clap::Args)]
pub struct Args {
    /// Check the nine archived processes and replay all outer predictions.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include per-fold metrics, timing boundaries and prediction comparisons.
    #[arg(long, requires = "archive")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    dataset: String,
    seed: u64,
    recipe_sha256: String,
    process: atlas::Timing,
    report: Value,
    exports: [String; K],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    folds_sha256: String,
    cli_sha256: String,
    trace_sha256: String,
    processes: Vec<Observation>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Predictions {
    dataset: String,
    seed: u64,
    fold: usize,
    process_sha256: String,
    selection_history: Vec<f64>,
    values: Vec<f64>,
}

impl Observation {
    // Include the actual timer and worker in the trace binding. A pair of
    // timings must not be interchangeable even for equal-sized runs.
    fn binding(&self, cli: &str) -> Result<String> {
        let bytes = serde_json::to_vec(&(
            cli,
            &self.dataset,
            self.seed,
            &self.recipe_sha256,
            &self.process,
            &self.report,
        ))?;
        sha256(bytes.as_slice())
    }
}

struct Design {
    width: usize,
    size: usize,
    shuffle: usize,
    epochs: usize,
    patience: usize,
}

fn design(name: &str) -> Design {
    let (width, size, shuffle, epochs, patience) = match name {
        "cars" => (32, 48, 8, 16, 4),
        "restaurants" => (16, 64, 16, 25, 5),
        "motion" => (64, 128, 64, 80, 10),
        _ => unreachable!("fixed comparison"),
    };
    Design {
        width,
        size,
        shuffle,
        epochs,
        patience,
    }
}

fn recipe(source: Source, seed: u64) -> Result<String> {
    let mut text = super::super::config(source.name, source.recipe)?;
    if source.name == "cars" {
        // This recipe uses the default seed in its block-style training section.
        text.push_str("\n  seed: 42\n");
    }
    seeded_text(&text, seed)
}

fn reference() -> Result<Value> {
    ensure!(
        digest(Path::new("benchmarks/cross-validation-protocol.md"))? == PLAN,
        "changed protocol"
    );
    let path = Path::new(RESULTS).join(super::FILE);
    ensure!(
        digest(&path)? == super::AUDITED,
        "changed original fold audit"
    );
    let earlier = read_json(&path)?;
    for (i, source) in SOURCES.into_iter().enumerate() {
        let path = Path::new("examples")
            .join(source.name)
            .join("validation.csv");
        let (_, audit) = Table::read(source)?;
        ensure!(
            digest(&path)? == SELECTION[i] && earlier["checks"][i]["audit"] == json!(audit),
            "changed {} inputs or assignments",
            source.name
        );
    }
    Ok(earlier)
}

fn model(id: usize) -> String {
    format!("fold-{id:03}/fit/best.safetensors")
}

fn relative_paths(run: &Path, report: &mut Value) -> Result<()> {
    for id in 0..K {
        let path = &mut report["folds"][id]["model"];
        ensure!(
            *path == json!(run.join(model(id))),
            "changed model location"
        );
        *path = model(id).into();
    }
    if let Some(csv) = report.get_mut("out_of_fold") {
        ensure!(
            csv["path"] == json!(run.join(jobs::CSV)),
            "changed prediction path"
        );
        csv["path"] = jobs::CSV.into();
    }
    Ok(())
}

fn history(base: &Path, name: &str, seed: u64, margin: f64, fit: &Value) -> Result<Vec<f64>> {
    let key = metrics::fields(name)[0];
    let mut scores = Vec::new();
    let mut accepted = Vec::new();
    let mut selected = Value::Null;
    let mut started = false;
    let mut stopped = false;
    for line in fs::read_to_string(base.join("fit/metrics.jsonl"))?.lines() {
        let row: Value = serde_json::from_str(line)?;
        ensure!(!stopped, "event after training stopped");
        match row["event"].as_str() {
            Some("start") => {
                ensure!(!started && row["warm_start"] == false && row["seed"] == seed);
                started = true;
            }
            Some("epoch") => {
                ensure!(started && row["epoch"] == scores.len() + 1);
                scores.push(
                    row["validation"][key]
                        .as_f64()
                        .context("selection metric")?,
                );
                if row["improved"]
                    .as_bool()
                    .context("missing checkpoint decision")?
                {
                    accepted.push(scores.len());
                    selected = row["validation"].clone();
                }
            }
            Some("checkpoint") => ensure!(started),
            Some("stop") => {
                ensure!(row["epoch"] == scores.len());
                stopped = true;
            }
            _ => anyhow::bail!("unexpected training event"),
        }
    }
    let choice = replay::Choice::predict(name, &scores, margin)?;
    choice.check(name, fit, &scores)?;
    ensure!(
        stopped
            && choice.accepted == accepted
            && choice.completed == scores.len()
            && fit["selection"] == selected,
        "changed training events"
    );
    Ok(scores)
}

/// Check the actual models after all timed commands have exited. The
/// archive references content digests, not SafeTensors metadata order.
fn check_files(worker: &Worker, run: &Path, name: &str, report: &Value, margin: f64) -> Result<()> {
    let seed = &report["training_seed"];
    let selection = digest(&run.join("selection.csv"))?;
    ensure!(report["selection"]["sha256"] == selection);
    let Design {
        width,
        size,
        shuffle,
        epochs,
        patience,
    } = design(name);
    let mut settings = json!({
        "seed":seed,"threads":1,"device":"cpu","batch_size":size,
        "shuffle_batches":shuffle,"epochs":epochs,"patience":patience,
        "checkpoint_steps":1000,"learning_rate":0.003,"weight_decay":0.01
    });
    if margin != 0. {
        settings["min_delta"] = margin.into();
    }
    for id in 0..K {
        let fit = &report["folds"][id];
        let base = run.join(format!("fold-{id:03}"));
        let path = run.join(model(id));
        let held = base.join("outer.csv");
        ensure!(
            digest(&base.join("train.csv"))? == fit["train"]["sha256"]
                && digest(&held)? == fit["outer"]["sha256"],
            "changed split"
        );
        let best = invoke(worker.command().arg("inspect").arg(&path))?;
        let last = invoke(
            worker
                .command()
                .arg("inspect")
                .arg(base.join("fit/latest.safetensors")),
        )?;
        let p = &last["progress"];
        ensure!(
            best["content_sha256"] == fit["content_sha256"]
                && best["profile"] == last["profile"]
                && p["best"]["epoch"] == fit["best_epoch"]
                && p["best"]["metrics"] == fit["selection"]
                && p["completed_epochs"] == fit["completed_epochs"]
                && p["inputs"]["train"]["sha256"] == fit["train"]["sha256"]
                && p["inputs"]["validation"]["sha256"] == selection
                && best["profile"]["model"] == json!({"width":width,"blocks":1})
                && p["settings"] == settings
                && p["device"] == "cpu",
            "checkpoint, report or recipe mismatch at fold {id}: {}",
            p["settings"]
        );
    }
    Ok(())
}

fn predict(worker: &Worker, run: &Path, name: &str, id: usize, fit: &Value) -> Result<Vec<f64>> {
    let size = design(name).size;
    let base = run.join(format!("fold-{id:03}"));
    let out = base.join("predictions.csv");
    let r = invoke(
        worker
            .command()
            .arg("predict")
            .arg(run.join(model(id)))
            .arg(base.join("outer.csv"))
            .args(["--threads", "1", "--batch-size", &size.to_string(), "-o"])
            .arg(&out),
    )?;
    ensure!(
        r["rows"] == fit["outer"]["rows"]
            && r["model_content_sha256"] == fit["content_sha256"]
            && r["batch_size"] == size
            && r["threads"] == 1
    );
    fixtures::csv_predictions(&out)
}

fn export(
    worker: &Worker,
    cli: &str,
    run: &Path,
    record: &mut Observation,
    trace: &mut records::Writer,
) -> Result<()> {
    let seed = record.seed;
    relative_paths(run, &mut record.report)?;
    check_files(worker, run, &record.dataset, &record.report, 0.)?;
    let process_sha256 = record.binding(cli)?;
    for (id, hash) in record.exports.iter_mut().enumerate() {
        let fit = &record.report["folds"][id];
        let base = run.join(format!("fold-{id:03}"));
        *hash = trace.line(&Predictions {
            dataset: record.dataset.clone(),
            seed,
            fold: id,
            process_sha256: process_sha256.clone(),
            selection_history: history(&base, &record.dataset, seed, 0., fit)?,
            values: predict(worker, run, &record.dataset, id, fit)?,
        })?;
    }
    Ok(())
}

fn collect() -> Result<PathBuf> {
    reference()?;
    let worker = Worker::rust("TabRivet", crate::build("tabrivet", true)?);
    let cli_sha256 = digest(&worker.bin)?;
    let dir = crate::output_dir("cross-validation.")?;
    println!("Saving cross-validation runs in {}", dir.display());
    let mut processes = Vec::new();
    for source in SOURCES {
        let base = dir.join(source.name);
        fs::create_dir(&base)?;
        for file in ["train.csv", "validation.csv"] {
            fs::copy(
                Path::new("examples").join(source.name).join(file),
                base.join(file),
            )?;
        }
        for seed in SEEDS {
            let path = base.join(format!("{seed}.yaml"));
            fs::write(&path, recipe(source, seed)?)?;
            let run = base.join(seed.to_string());
            println!("{} · seed {seed} · {K} fits", source.name);
            let (mut process, report) = atlas::worker(
                worker
                    .command()
                    .arg("cross-validate")
                    .arg(&path)
                    .args([
                        "--group",
                        source.id,
                        "--folds",
                        &K.to_string(),
                        "--split-seed",
                        &SEED.to_string(),
                        "--run",
                    ])
                    .arg(&run),
            )?;
            if !cfg!(any(target_os = "macos", target_os = "linux")) {
                process.peak_rss_bytes = None;
            }
            ensure!(
                report == read_json(&run.join("report.json"))?,
                "CLI differs from report.json"
            );
            processes.push(Observation {
                dataset: source.name.into(),
                seed,
                recipe_sha256: digest(&path)?,
                process,
                report,
                exports: Default::default(),
            });
        }
    }
    // Retain the first measurements independently of export or replay.
    save(
        &dir.join("measurements.json"),
        &json!({"cli_sha256":cli_sha256,"processes":processes}),
    )?;
    let file = dir.join(TRACE);
    let mut trace = records::Writer::new(&file)?;
    for r in &mut processes {
        let run = dir.join(&r.dataset).join(r.seed.to_string());
        export(&worker, &cli_sha256, &run, r, &mut trace)
            .with_context(|| format!("checking {}", run.display()))?;
    }
    let trace_sha256 = trace.finish(&file)?;
    ensure!(
        digest(&worker.bin)? == cli_sha256,
        "worker changed during run"
    );
    let archive = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        folds_sha256: super::AUDITED.into(),
        cli_sha256,
        trace_sha256,
        processes,
    };
    save(&dir.join(FILE), &serde_json::to_value(archive)?)?;
    Ok(dir)
}

pub(in crate::compare) use replay::verified;

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(path) => path,
        None => collect()?,
    };
    let (out, _) = verified(&root)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    println!("Three seeds · pooled → equal fold (Δ) · NDCG/MRR@10 ↑ · log loss ↓ · accuracy/F1 ↑");
    for key in ["summaries", "previous_motion"] {
        if key == "previous_motion" {
            println!("Earlier paired Motion exports · identical scoring for both engines");
        }
        for r in out[key].as_array().unwrap() {
            print_summary(r);
        }
    }
    println!("Motion vs archived TabRivet: {}", out["motion_comparison"]);
    Ok(())
}

fn print_summary(r: &Value) {
    let name = r["dataset"].as_str().unwrap();
    print!("{name} · {}", r["engine"].as_str().unwrap());
    for &key in metrics::fields(name) {
        print!(
            " · {key} {:.6} → {:.6} ({:+.6})",
            r["pooled"][key].as_f64().unwrap(),
            r["equal_fold"][key].as_f64().unwrap(),
            r["delta"][key].as_f64().unwrap()
        );
    }
    println!();
    let cost = &r["cost"];
    if let Some(ms) = cost["wall_ms"].as_f64() {
        let peak = |field: &str| {
            cost[field].as_u64().map_or_else(
                || "—".into(),
                |v| format!("{v} B ({:.3} MiB)", v as f64 / 1_048_576.),
            )
        };
        println!(
            "  Five fits · wall {ms:.2} ms ↓ · exit peak {} ↓ · splits {} B · selection {} B",
            peak("peak_bytes"),
            cost["split_bytes"],
            cost["selection_bytes"]
        );
        println!(
            "  Before report · {:.2} ms ↓ · peak {} ↓",
            cost["operation_ms"].as_f64().unwrap(),
            peak("pre_report_bytes")
        );
    }
}
