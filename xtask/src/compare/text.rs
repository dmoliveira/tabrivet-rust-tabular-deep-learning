//! Common release process boundaries for sparse text experiments.
pub(super) mod stats;

use super::{
    Worker,
    atlas::{Timing, worker},
    digest, save, valid_hash,
};
use crate::{artifact, build, ram_mib};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

pub(super) const SEEDS: [u64; 3] = [42, 7, 123];

pub(super) fn methods(trees: bool) -> &'static [&'static str] {
    const METHODS: [&str; 3] = ["logistic", "relu32", "trees"];
    &METHODS[..if trees { 3 } else { 2 }]
}

#[derive(Clone, Copy)]
pub(super) enum Task {
    News,
    Sentiment(usize), // Number of frozen columns for this representation.
}

#[derive(Serialize, Deserialize)]
pub(super) struct Export {
    pub process: Timing,
    pub csv_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub method: String,
    pub seed: u64,
    pub process: Timing,
    pub history: Value,
    pub model_bytes: u64,
    pub model_sha256: String,
    pub exports: BTreeMap<String, Export>,
}

impl Fit {
    pub fn folder(&self, root: &Path) -> PathBuf {
        root.join(format!("{}-{}", self.method, self.seed))
    }

    pub fn identity(&self) -> &str {
        if self.method == "trees" {
            &self.model_sha256
        } else {
            self.history["content_sha256"].as_str().unwrap_or_default()
        }
    }

    // Metadata maps inside SafeTensors may serialize in different orders.
    // Compare the loaded parameters, full trajectory and exported predictions.
    pub fn matches_validation(&self, other: &Self) -> Result<()> {
        ensure!(
            self.method == other.method
                && self.seed == other.seed
                && self.identity() == other.identity()
                && self.history["best_epoch"] == other.history["best_epoch"]
                && self.history["online_loss"] == other.history["online_loss"]
                && self.history["validation_loss"] == other.history["validation_loss"]
                && self.exports.get("validation").is_some_and(|a| other
                    .exports
                    .get("validation")
                    .is_some_and(|b| a.csv_sha256 == b.csv_sha256)),
            "changed validation fit: {} seed {}",
            self.method,
            self.seed
        );
        Ok(())
    }

    pub fn check(&self, task: Task) -> Result<()> {
        let (width, classes, epochs, rounds) = match task {
            Task::News => (23_104, 4, 8, 300),
            Task::Sentiment(width) => (width, 2, 12, 200),
        };
        self.process.check()?;
        ensure!(
            (1..=100_000).contains(&width)
                && self.model_bytes > 0
                && valid_hash(&self.model_sha256)
        );
        let h = &self.history;
        let losses: Vec<f64> = serde_json::from_value(h["validation_loss"].clone())?;
        ensure!(!losses.is_empty() && losses.iter().all(|v| v.is_finite() && *v >= 0.));
        let mut best = 0;
        for i in 1..losses.len() {
            if self.method == "trees" {
                ensure!(i - best <= 25, "tree patience exceeded");
            }
            if losses[i] < losses[best] {
                best = i;
            }
        }
        ensure!(
            h["best_epoch"] == best + 1
                && h["fit_seconds"]
                    .as_f64()
                    .is_some_and(|v| v > 0. && v <= self.process.wall_seconds)
        );
        if self.method == "trees" {
            ensure!(losses.len() == rounds.min(best + 26));
        } else {
            let params = if self.method == "logistic" {
                (width + 1) * classes
            } else {
                (width + 1) * 32 + 33 * classes
            };
            let online: Vec<f64> = serde_json::from_value(h["online_loss"].clone())?;
            ensure!(
                losses.len() == epochs
                    && online.len() == epochs
                    && online.iter().all(|&v| v >= 0.)
                    && h["parameters"] == params
                    && h["fit_bytes"].as_u64().is_some_and(|v| v > 0)
                    && h["content_sha256"].as_str().is_some_and(valid_hash)
            );
        }
        for export in self.exports.values() {
            export.process.check()?;
            ensure!(valid_hash(&export.csv_sha256));
        }
        Ok(())
    }
}

pub(super) struct Workers {
    pub prepare: Worker,
    pub native: Worker,
    trees: Option<Worker>,
}

impl Workers {
    pub fn build(library: Option<&Path>) -> Result<Self> {
        Ok(Self {
            prepare: Worker::rust("prepare", artifact("xtask", &["--release", "-p", "xtask"])?),
            native: Worker::rust("TabRivet", build("topics", true)?),
            trees: library.map(Worker::trees).transpose()?,
        })
    }

    pub fn hashes(&self) -> Result<BTreeMap<String, String>> {
        let mut hashes = BTreeMap::from([
            ("prepare".into(), digest(&self.prepare.bin)?),
            ("topics".into(), digest(&self.native.bin)?),
        ]);
        if let Some(trees) = &self.trees {
            hashes.insert("trees".into(), digest(&trees.bin)?);
            hashes.insert("xgboost".into(), digest(trees.library.as_ref().unwrap())?);
        }
        Ok(hashes)
    }

    fn command(&self, task: Task, method: &str, op: &str) -> Command {
        if method == "trees" {
            let mut cmd = self
                .trees
                .as_ref()
                .expect("requested tree worker")
                .command();
            let name = match task {
                Task::News => "news",
                Task::Sentiment(_) => "sentiment",
            };
            cmd.arg(format!("{name}-{op}"));
            cmd
        } else {
            let mut cmd = self.native.command();
            cmd.arg(op);
            if matches!(task, Task::Sentiment(_)) {
                cmd.args(["--task", "sentiment"]);
            }
            cmd
        }
    }

    pub fn train(
        &self,
        task: Task,
        root: &Path,
        data: &Path,
        method: &str,
        seed: u64,
    ) -> Result<Fit> {
        let dir = root.join(format!("{method}-{seed}"));
        fs::create_dir(&dir)?;
        let mut cmd = self.command(task, method, "fit");
        cmd.arg(data).arg(&dir).arg(seed.to_string());
        if method != "trees" {
            cmd.arg(method);
        }
        let (process, history) = worker(&cmd)?;
        save(&dir.join("history.json"), &history)?;
        let path = dir.join(model_name(method));
        let fit = Fit {
            method: method.into(),
            seed,
            process,
            history,
            model_bytes: fs::metadata(&path)?.len(),
            model_sha256: digest(&path)?,
            exports: BTreeMap::new(),
        };
        fit.check(task)?;
        println!(
            "{method} · seed {seed} · best {} · {:.4} s · peak {}",
            fit.history["best_epoch"],
            fit.process.wall_seconds,
            ram_mib(&json!(fit.process.peak_rss_bytes))
        );
        Ok(fit)
    }

    pub fn export(
        &self,
        task: Task,
        root: &Path,
        data: &Path,
        fit: &mut Fit,
        split: &str,
        rows: usize,
    ) -> Result<()> {
        let dir = fit.folder(root);
        let model = dir.join(model_name(&fit.method));
        ensure!(
            digest(&model)? == fit.model_sha256,
            "changed selected model"
        );
        let (process, result) = worker(
            self.command(task, &fit.method, "predict")
                .arg(data)
                .arg(&dir)
                .arg(split),
        )?;
        ensure!(
            digest(&model)? == fit.model_sha256
                && result["rows"] == rows
                && (fit.method == "trees"
                    || result["content_sha256"] == fit.history["content_sha256"])
        );
        fit.exports.insert(
            split.into(),
            Export {
                process,
                csv_sha256: digest(&dir.join(format!("{split}.csv")))?,
            },
        );
        Ok(())
    }
}

fn model_name(method: &str) -> &'static str {
    if method == "trees" {
        "trees.ubj"
    } else {
        "best.safetensors"
    }
}

// Platform log implementations may differ by a few ulps.
pub(super) fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(v, w)| same(v, w))
        }
        (Value::Number(x), Value::Number(y)) if x.is_f64() && y.is_f64() => {
            (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-12
        }
        _ => a == b,
    }
}
