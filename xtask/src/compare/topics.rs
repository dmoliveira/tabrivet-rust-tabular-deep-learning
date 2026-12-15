//! Chronological classification from sparse headlines. Every worker is a
//! fresh release process. Only the preparation worker reads the ZIP.
mod collect;
mod stats;
mod trace;

use super::{atlas::Timing, digest, read_json, valid_hash};
use crate::{datasets::news, ram_mib};
use anyhow::{Context, Result, ensure};
use flate2::bufread::GzDecoder;
use news::{KEPT as ROWS, KEPT_STORIES as STORIES, NAMES as SPLITS};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

const FILE: &str = "native-topics.json";
const TRACE: &str = "native-topics.f32.gz";
const AUDITED: &str = "7656e634509e8262b6731145a2dc8f986d57efb2edae1169d24376d20ae69b6e";
const VALIDATION: &str = "3e21e290a0c5f223a11d3becf4c69d6b96567ffbec86d33c04f5d0495653b4c3";
const VOCAB: &str = "b5fea652510f9a0bbd7adfd8c7b76709607b2ff6db60d090d4a99a0095608e40";
const TOPICS: [&str; 4] = ["business", "entertainment", "health", "technology"];
const METHODS: [&str; 3] = ["logistic", "relu32", "trees"];
const SEEDS: [u64; 3] = [42, 7, 123];

#[derive(clap::Args)]
pub struct Args {
    /// Add the official XGBoost 3.4.1 shared library as a reference.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// After all validation fits, also prepare and score July–August.
    #[arg(long)]
    include_test: bool,
    /// Verify predictions and scores offline. Optionally pass a local run directory.
    #[arg(long, num_args=0..=1, default_missing_value="benchmarks/results", conflicts_with_all=["xgboost","include_test"])]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Input {
    pub source: Value,
    pub hashes: BTreeMap<String, String>,
    pub topics: [usize; 4],
    pub story_sizes: Vec<usize>,
    pub matrix: Value,
    pub active_histogram: Vec<usize>,
    pub encoding: Timing,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Export {
    pub process: Timing,
    csv_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub method: String,
    pub seed: u64,
    pub process: Timing,
    pub history: Value,
    pub model_bytes: u64,
    model_sha256: String,
    pub exports: BTreeMap<String, Export>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Study {
    version: u32,
    settings: Value,
    workers: BTreeMap<String, String>,
    pub preparation: Vec<Timing>,
    pub inputs: BTreeMap<String, Input>,
    pub fits: Vec<Fit>,
    pub scores: BTreeMap<String, Value>,
    selected: String,
    trace_sha256: String,
}

fn settings(trees: bool) -> Value {
    let mut s = json!({
        "source_sha256":news::SHA256,"vocabulary_sha256":VOCAB, "topics":TOPICS,
        "seeds":SEEDS, "selection_split":"validation", "metric":"log_loss",
        "features":"title only, lowercase Unicode alphanumeric runs, binary presence",
        "min_train_df":3, "threads":1,
        "optimizer":"online AdaGrad", "initial_accumulator":0.01, "epochs":8,
        "logistic":{"learning_rate":0.10}, "relu32":{"learning_rate":0.03,"hidden":32,"active_inputs":9},
    });
    if trees {
        s["trees"] = json!({"xgboost":"3.4.1","booster":"gbtree","tree_method":"hist","device":"cpu",
            "objective":"multi:softprob","eta":0.2,"max_depth":6,"max_rounds":300,"patience":25,
            "selection_metric":"mlogloss", "absent":"missing","boost_from_average":1});
    }
    s
}

fn methods(trees: bool) -> &'static [&'static str] {
    &METHODS[..if trees { 3 } else { 2 }]
}

impl Input {
    fn check(&self, i: usize) -> Result<()> {
        self.encoding.check()?;
        let rows = ROWS[i];
        ensure!(
            self.active_histogram.len() <= 4097
                && self.active_histogram.iter().all(|&n| n <= rows)
                && self.topics.iter().all(|&n| n <= rows)
                && self.story_sizes.len() == STORIES[i]
                && self.story_sizes.iter().all(|&n| (1..=rows).contains(&n))
        );
        ensure!(self.active_histogram.iter().sum::<usize>() == rows);
        let nnz = self
            .active_histogram
            .iter()
            .enumerate()
            .map(|(i, &n)| i * n)
            .sum::<usize>();
        let m = &self.matrix;
        let raw = news::RAW[i];
        let blocked = news::BLOCKED[i];
        ensure!(
            self.source["rows"] == rows
                && self.source["stories"] == STORIES[i]
                && self.source["raw_rows"] == raw
                && self.source["raw_stories"] == news::RAW_STORIES[i]
                && self.source["blocked"] == blocked
                && self.source["duplicates"] == raw - blocked - rows
                && self.story_sizes.is_sorted()
                && self.story_sizes.iter().sum::<usize>() == rows
                && self.topics.iter().sum::<usize>() == rows
                && !self.topics.contains(&0)
                && m["columns"] == 23_104
                && m["rows"] == rows
                && m["nonzero"] == nnz
                && m["dense_bytes"] == rows as u64 * 23_104 * 4
                && [4, 8]
                    .into_iter()
                    .any(|n| m["sparse_bytes"] == 8 * nnz + n * (rows + 1))
                && m["density"]
                    .as_f64()
                    .is_some_and(|x| (x - nnz as f64 / rows as f64 / 23_104.).abs() < 1e-12),
            "incorrect News counts: {}",
            SPLITS[i]
        );
        for name in ["csr", "csv", "labels", "groups"] {
            ensure!(self.hashes.get(name).is_some_and(|h| valid_hash(h)));
        }
        // First two windows pinned before fitting; test pinned at publication.
        ensure!(
            self.hashes["csv"]
                == [
                    "5b8cf1a8d2cb9e6ce79c78af1e75a301231edc922c1b5fa3b4af67525a605f6a",
                    "55f7b8eda17c8389856a5d016063323b6803cdbce763453f5e9309ee96ef49b8",
                    "36c928d6892d214a7496316c3bc1566114fd9da7083f5d1f1d3798d3704d11f7",
                ][i]
                && self.hashes["csr"]
                    == [
                        "e4202f544b9233da54c126cf7206bb8fdf6b31ae950877b876132556c65a9be4",
                        "c2ab93b7a69ba8bb65384facfed0a5527d209cdd26e34f37be78026795cc5964",
                        "53ed35576e83ee0593c55ca17ceee7c2b33b7c6b06d395118038d36b111d5391",
                    ][i],
            "changed {} headlines or word columns",
            SPLITS[i]
        );
        Ok(())
    }
}

impl Fit {
    fn folder(&self, root: &Path) -> PathBuf {
        root.join(format!("{}-{}", self.method, self.seed))
    }

    fn check(&self) -> Result<()> {
        self.process.check()?;
        ensure!(self.model_bytes > 0 && valid_hash(&self.model_sha256));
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
            ensure!(losses.len() == 300.min(best + 26));
        } else {
            let params = if self.method == "logistic" {
                23_105 * 4
            } else {
                23_105 * 32 + 33 * 4
            };
            let online: Vec<f64> = serde_json::from_value(h["online_loss"].clone())?;
            ensure!(
                losses.len() == 8
                    && online.len() == 8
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

// Platform log implementations may differ by a few ulps.
fn same(a: &Value, b: &Value) -> bool {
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

// The first run stopped at validation. Check that all designs reached the
// later window with the same parameters, not just the same mean score.
fn frozen(dir: &Path, study: &Study) -> Result<()> {
    let path = dir.join("native-topics-validation.json");
    ensure!(digest(&path)? == VALIDATION, "changed validation record");
    let first: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(
        first.settings == study.settings
            && first.fits.len() == study.fits.len()
            && first.selected == study.selected
            && first.scores.len() == 1
            && first.scores["validation"] == study.scores["validation"]
    );
    for split in ["train", "validation"] {
        ensure!(first.inputs[split].hashes == study.inputs[split].hashes);
    }
    for (a, b) in first.fits.iter().zip(&study.fits) {
        ensure!(
            a.method == b.method
                && a.seed == b.seed
                && if a.method == "trees" {
                    a.model_sha256 == b.model_sha256
                } else {
                    a.history["content_sha256"] == b.history["content_sha256"]
                }
                && a.history["best_epoch"] == b.history["best_epoch"]
                && a.history["online_loss"] == b.history["online_loss"]
                && a.history["validation_loss"] == b.history["validation_loss"]
                && a.exports["validation"].csv_sha256 == b.exports["validation"].csv_sha256,
            "changed validation fit: {} seed {}",
            a.method,
            a.seed
        );
    }
    Ok(())
}

pub(super) fn verified(dir: &Path) -> Result<Study> {
    let file = dir.join(FILE);
    if dir == Path::new("benchmarks/results") {
        ensure!(
            digest(&file)? == AUDITED,
            "published topic evidence changed"
        );
    }
    let s: Study = serde_json::from_value(read_json(&file)?)?;
    let trees = s.workers.contains_key("trees");
    let test = s.inputs.contains_key("test");
    let n = 2 + usize::from(test);
    ensure!(
        s.version == 1
            && s.settings == settings(trees)
            && s.workers.len() == if trees { 4 } else { 2 }
            && s.preparation.len() == n - 1
            && s.inputs.len() == n
            && s.scores.len() == n - 1
            && s.fits.len() == methods(trees).len() * 3
    );
    for name in ["prepare", "topics", "trees", "xgboost"]
        .iter()
        .take(if trees { 4 } else { 2 })
    {
        ensure!(s.workers.get(*name).is_some_and(|h| valid_hash(h)));
    }
    for t in &s.preparation {
        t.check()?;
    }
    for (i, fit) in s.fits.iter().enumerate() {
        ensure!(
            fit.method == METHODS[i / 3] && fit.seed == SEEDS[i % 3] && fit.exports.len() == n - 1
        );
        fit.check()?;
    }
    let file = dir.join(TRACE);
    ensure!(digest(&file)? == s.trace_sha256, "changed News predictions");
    let mut stream = BufReader::new(GzDecoder::new(BufReader::new(File::open(file)?)));
    for (i, &split) in SPLITS[..n].iter().enumerate() {
        let input = s.inputs.get(split).context("missing split")?;
        input.check(i)?;
        let fits = if i == 0 { &[][..] } else { s.fits.as_slice() };
        let trace = trace::Split::replay(split, input, fits, ROWS[i], &mut stream)?;
        if i > 0 {
            let results = trace.summarize(&s.inputs["train"], fits)?;
            ensure!(
                s.scores
                    .get(split)
                    .is_some_and(|stored| same(stored, &results)),
                "News {split} scores do not match forecasts"
            );
            if i == 1 {
                ensure!(s.selected == results["lowest_loss"]);
            }
        }
    }
    ensure!(
        stream.fill_buf()?.is_empty() && stream.into_inner().into_inner().fill_buf()?.is_empty(),
        "extra News trace data"
    );
    if dir == Path::new("benchmarks/results") {
        frozen(dir, &s)?;
    }
    Ok(s)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::run(args.xgboost.as_deref(), args.include_test)?,
    };
    let s = verified(&dir)?;
    println!(
        "News · 253,441 training titles · 23,104 word columns · validation chose {}",
        s.selected
    );
    for fit in &s.fits {
        println!(
            "  {} · seed {} · pass {} · fit {:.3} s · peak {}",
            fit.method,
            fit.seed,
            fit.history["best_epoch"],
            fit.process.wall_seconds,
            ram_mib(&json!(fit.process.peak_rss_bytes))
        );
    }
    for split in ["validation", "test"] {
        let Some(report) = s.scores.get(split) else {
            continue;
        };
        let p = &report["prior"];
        println!(
            "{split} · {} titles · {} stories · mean over paired seeds",
            p["support"], p["stories"]
        );
        for name in ["prior", "logistic", "relu32", "trees"] {
            let m = if name == "prior" {
                p
            } else {
                &report["models"][name]["mean"]
            };
            if m.is_null() {
                continue;
            }
            let [loss, story, acc, f1] = ["log_loss", "story_log_loss", "accuracy", "macro_f1"]
                .map(|k| m[k].as_f64().unwrap());
            println!(
                "  {name} · log loss ↓ {loss:.6} · equal story ↓ {story:.6} · accuracy ↑ {acc:.6} · macro F1 ↑ {f1:.6}"
            );
        }
    }
    println!("Verified {}", dir.join(FILE).display());
    Ok(())
}
