//! Compare two training readers at a fixed row order. A separate validation
//! grid changes the order; it never enters the paired resource summaries.
mod search;

use super::{
    digest, invoke, read_json, save,
    trials::{self, SIDES},
    valid_hash,
};
use crate::{install::sha256, replay::timed};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// A separate copy of the pre-packing release CLI.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Reuse a completed `tune` run of examples/msnbc/shuffle.yaml.
    #[arg(long, requires = "previous")]
    search: Option<PathBuf>,
    /// Check the published timings and validation grid offline.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-packed-training.json";
const AUDITED: &str = "e5061b047efd4d83b738ab665436d5a341f62ca6757bd05111bb0de2966eea47";
const LIMIT: usize = 64 << 20;

#[derive(Clone, Copy)]
struct Recipe {
    name: &'static str,
    dataset: &'static str,
    file: &'static str,
    batch: usize,
    blocks: usize,
}

const CASES: [Recipe; 5] = [
    Recipe {
        name: "Clicks · 16",
        dataset: "msnbc",
        file: "next",
        batch: 512,
        blocks: 16,
    },
    Recipe {
        name: "Clicks · 256",
        dataset: "msnbc",
        file: "next",
        batch: 512,
        blocks: 256,
    },
    Recipe {
        name: "Letters",
        dataset: "letters",
        file: "classifier",
        batch: 256,
        blocks: 16,
    },
    Recipe {
        name: "Bikes",
        dataset: "bikes",
        file: "poisson",
        batch: 32,
        blocks: 18,
    },
    Recipe {
        name: "Cars",
        dataset: "cars",
        file: "ranking",
        batch: 48,
        blocks: 8,
    },
];

impl Recipe {
    fn source(self) -> PathBuf {
        Path::new("examples").join(self.dataset)
    }

    fn recipe(self) -> Result<String> {
        let mut yaml = fs::read_to_string(self.source().join(format!("{}.yaml", self.file)))?;
        if self.blocks == 256 {
            ensure!(yaml.matches("training: {").count() == 1);
            yaml = yaml.replace("training: {", "training: {shuffle_batches: 256, ");
        }
        Ok(yaml)
    }

    fn hashes(self) -> Result<[String; 3]> {
        Ok([
            sha256(self.recipe()?.as_bytes())?,
            digest(&self.source().join("train.csv"))?,
            digest(&self.source().join("validation.csv"))?,
        ])
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Identity {
    model_content_sha256: String,
    checkpoint_content_sha256: String,
    validation_csv_sha256: String,
    epochs_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: trials::Trial,
    fit_seconds: f64,
    fit_peak_bytes: Option<u64>,
    identity: Identity,
}

#[derive(Serialize, Deserialize)]
struct Case {
    name: String,
    hashes: [String; 3],
    profile: Value,
    inputs: Value,
    buffers: Value,
    best: Value,
    samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    previous_sha256: String,
    current_sha256: String,
    cases: Vec<Case>,
    grid: search::Grid,
}

pub(super) struct Summary {
    pub name: &'static str,
    pub dense_bytes: usize,
    pub packed_bytes: usize,
    pub stats: trials::Comparison,
}

impl Case {
    fn summary(&self, recipe: Recipe) -> Result<Summary> {
        ensure!(self.name == recipe.name && self.hashes == recipe.hashes()?);
        let [_, train, validation] = &self.hashes;
        ensure!(
            self.inputs["train"]["sha256"] == *train
                && self.inputs["validation"]["sha256"] == *validation
                && self.best["metrics"]["rows"] == self.inputs["validation"]["rows"]
                && self.best["epoch"].as_u64().is_some_and(|k| k > 0)
        );
        let numbers = self.profile["columns"]
            .as_array()
            .context("missing columns")?
            .len();
        let categories = self.profile["vocabularies"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        let mut width = 2 * numbers;
        for v in categories {
            width += v["width"].as_u64().context("missing width")? as usize;
        }
        // Reconstruct the two configured limits without using the reader.
        let rows = recipe.batch * recipe.blocks;
        let dense_bytes = (4 * width + 12) * rows;
        let per_row = 4 * (numbers + 1) + 2 * categories.len();
        let positions = if self.profile["schema"]["task"] == "ranking" {
            8 * recipe.blocks
        } else {
            4 * rows
        };
        let packed_bytes = per_row * rows + positions;
        ensure!(
            dense_bytes <= LIMIT
                && packed_bytes < dense_bytes
                && self.buffers
                    == json!({
                        "shuffle_rows": rows,
                        "shuffle_bytes": packed_bytes,
                        "max_shuffle_batches": (LIMIT / (packed_bytes / recipe.blocks)).min(1024),
                        "batch_bytes": 4 * (width + 1) * recipe.batch
                    }),
            "input budgets disagree for {}",
            self.name
        );
        let stats = trials::compare(self.samples.iter().map(|s| (&s.trial, s.fit_seconds)))?;
        let first = &self.samples[0].identity;
        for h in [
            &first.model_content_sha256,
            &first.checkpoint_content_sha256,
            &first.validation_csv_sha256,
            &first.epochs_sha256,
        ] {
            ensure!(valid_hash(h));
        }
        ensure!(
            self.samples
                .iter()
                .all(|s| s.identity == *first && s.fit_peak_bytes != Some(0)),
            "training outcome changed for {}",
            recipe.name
        );
        Ok(Summary {
            name: recipe.name,
            dense_bytes,
            packed_bytes,
            stats,
        })
    }
}

fn id(artifact: &Value) -> Result<String> {
    Ok(artifact["content_sha256"]
        .as_str()
        .context("missing content hash")?
        .into())
}

// Keep all epochs, removing only runtime and RAM readings.
fn epochs(path: &Path) -> Result<Vec<Value>> {
    let mut rows = vec![];
    for line in fs::read_to_string(path.join("metrics.jsonl"))?.lines() {
        let mut row: Value = serde_json::from_str(line)?;
        if row["event"] == "epoch" {
            let event = row.as_object_mut().context("invalid epoch")?;
            event.remove("elapsed_seconds");
            event.remove("peak_rss_bytes");
            ensure!(event["epoch"] == rows.len() + 1);
            rows.push(row);
        }
    }
    Ok(rows)
}

fn measure(recipe: Recipe, root: &Path, previous: &Path, current: &Path) -> Result<Case> {
    let dir = root.join(format!("{}-{}", recipe.dataset, recipe.blocks));
    fs::create_dir(&dir)?;
    let hashes = recipe.hashes()?;
    let config = dir.join("fit.yaml");
    fs::write(&config, recipe.recipe()?)?;
    for name in ["train.csv", "validation.csv"] {
        fs::copy(recipe.source().join(name), dir.join(name))?;
    }
    let check = |bin: &Path| invoke(Command::new(bin).arg("check").arg(&config));
    let old = check(previous)?;
    let mut new = check(current)?;
    ensure!(old["inputs"] == new["inputs"] && old["profile"] == new["profile"]);
    let mut case = Case {
        name: recipe.name.into(),
        hashes,
        profile: new["profile"].take(),
        inputs: new["inputs"].take(),
        buffers: new["buffers"].take(),
        best: Value::Null,
        samples: vec![],
    };
    for (round, side) in trials::schedule(&SIDES) {
        let cli = if side == SIDES[0] { previous } else { current };
        let run = dir.join(format!("{round}-{side}"));
        let job = timed(
            Command::new(cli)
                .arg("train")
                .arg(&config)
                .args(["--quiet", "--run"])
                .arg(&run),
            None,
            0,
        )?;
        let fit = &job["result"];
        // Inspect, hash and export outside the timed training process.
        save(&run.join("fit.json"), &job)?;
        let inspect = |file: &str| invoke(Command::new(cli).arg("inspect").arg(run.join(file)));
        let model = inspect("best.safetensors")?;
        let latest = inspect("latest.safetensors")?;
        let progress = &latest["progress"];
        let settings = &progress["settings"];
        let log = epochs(&run)?;
        if case.samples.is_empty() {
            case.best = fit["best"].clone();
        }
        ensure!(
            fit["inputs"] == case.inputs
                && fit["best"] == case.best
                && fit["device"] == "cpu"
                && fit["rows_in_epoch"] == 0
                && fit["completed_epochs"] == log.len()
                && log.last().is_some_and(|e| e["validation"] == fit["last"])
                && (side == SIDES[0] || fit["buffers"] == case.buffers)
                && model["profile"] == case.profile
                && latest["profile"] == case.profile
                && progress["best"] == case.best
                && progress["inputs"] == case.inputs
                && settings["batch_size"] == recipe.batch
                && settings["shuffle_batches"] == recipe.blocks
                && settings["threads"] == if recipe.dataset == "letters" { 2 } else { 1 }
                && settings["seed"] == 42,
            "inconsistent fit in {}",
            run.display()
        );
        let csv = run.join("validation.csv");
        let export = invoke(
            Command::new(cli)
                .arg("predict")
                .arg(run.join("best.safetensors"))
                .arg(dir.join("validation.csv"))
                .arg("-o")
                .arg(&csv),
        )?;
        ensure!(
            export["rows"] == case.inputs["validation"]["rows"]
                && export["model_content_sha256"] == model["content_sha256"]
        );
        let identity = Identity {
            model_content_sha256: id(&model)?,
            checkpoint_content_sha256: id(&latest)?,
            validation_csv_sha256: digest(&csv)?,
            epochs_sha256: sha256(serde_json::to_vec(&log)?.as_slice())?,
        };
        ensure!(
            case.samples.first().is_none_or(|s| s.identity == identity),
            "changed model, checkpoint, prediction CSV or validation log in {}",
            run.display()
        );
        case.samples.push(Sample {
            trial: trials::Trial::new(round, side, &job)?,
            fit_seconds: fit["elapsed_seconds"]
                .as_f64()
                .context("missing fit time")?,
            fit_peak_bytes: fit["peak_rss_bytes"].as_u64(),
            identity,
        });
    }
    ensure!(digest(&config)? == case.hashes[0]);
    case.summary(recipe)?;
    Ok(case)
}

fn run_study(previous: &Path, search: Option<&Path>) -> Result<PathBuf> {
    let previous = previous.canonicalize()?;
    let previous_sha256 = digest(&previous)?;
    let current = crate::build("tabrivet", true)?;
    let current_sha256 = digest(&current)?;
    ensure!(
        previous_sha256 != current_sha256 && digest(&previous)? == previous_sha256,
        "use a separate copy of the previous release CLI"
    );
    let dir = crate::output_dir("packed-training.")?;
    println!("Saving fits and validation exports under {}", dir.display());
    let grid = search::measure(&dir, &current, search)?;
    let mut cases = vec![];
    for recipe in CASES {
        println!("{} · two warm-ups, six alternating pairs", recipe.name);
        cases.push(measure(recipe, &dir, &previous, &current)?);
    }
    ensure!(
        digest(&previous)? == previous_sha256 && digest(&current)? == current_sha256,
        "CLI changed during training"
    );
    let study = Study {
        previous_sha256,
        current_sha256,
        cases,
        grid,
    };
    save(&dir.join(FILE), &serde_json::to_value(study)?)?;
    Ok(dir)
}

pub(super) fn verify(dir: &Path, archive: bool) -> Result<(Vec<Summary>, search::Grid)> {
    let path = dir.join(FILE);
    if archive {
        ensure!(digest(&path)? == AUDITED, "packed training archive changed");
    }
    let study: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(
        valid_hash(&study.previous_sha256)
            && valid_hash(&study.current_sha256)
            && study.previous_sha256 != study.current_sha256
            && study.cases.len() == CASES.len()
    );
    let summaries = study
        .cases
        .iter()
        .zip(CASES)
        .map(|(case, recipe)| case.summary(recipe))
        .collect::<Result<Vec<_>>>()?;
    study.grid.check(&study.cases)?;
    Ok((summaries, study.grid))
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        PathBuf::from("benchmarks/results")
    } else {
        run_study(
            args.previous.as_deref().context("missing --previous")?,
            args.search.as_deref(),
        )?
    };
    let (summaries, grid) = verify(&dir, args.archive)?;
    for s in summaries {
        println!(
            "{} · shuffle budget {} → {} bytes",
            s.name, s.dense_bytes, s.packed_bytes
        );
        s.stats.print("fit");
    }
    for t in grid.trials {
        println!(
            "{} batches · mean validation log loss ↓ {:.8} · {} packed bytes",
            t.blocks, t.mean, t.bytes
        );
    }
    Ok(())
}
