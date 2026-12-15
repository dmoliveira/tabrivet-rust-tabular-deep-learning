//! Train on two review sites. The third is opened only after the model
//! selection step. Every fit and probability export is a fresh process.
mod collect;
mod trace;

use super::{
    atlas::Timing,
    digest, read_json,
    text::{Fit, SEEDS, Task, methods, same},
    valid_hash,
};
use crate::datasets::sentences::{NAMES, SHA256};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const FILE: &str = "native-sentiment.json";
const TRACE: &str = "native-sentiment-forecasts.json.gz";
const AUDITED: &str = "4233c50dd962305bb40e029689c4ba9bc383b163c5f3fbc8cfa3dec993f57d36";
const VALIDATION: &str = "4778af1b557c8bbb9bef8c87afbde72e27ff4a986f98f296bffc140cf38783af";
const LABELS: [&str; 2] = ["negative", "positive"];
const ENCODINGS: [&str; 2] = ["words", "triples"];
const WIDTH: [usize; 2] = [1168, 3477];
const TERMS: [&str; 2] = [
    "959a4bc5022ddcdfb58c83fe319d607da68ed17bfcdcd645aa43683375adb4c3",
    "45d8ef455050409fe7c00f0c434f5e6cc628d6a9d778f9e9f27ec542af1ca728",
];
// Include both matrix hashes, bag and label order and all integer coverage
// counts. Omit timings, floating-point density and platform-sized offsets.
const INPUTS: [&str; 4] = [
    "5f238bc62ac3ae9c6fa1d3e409cdaee475e159549c4e240b7cad2797f8ba67eb",
    "dee3122d52a819a67929f510b06479817726b7e1e76cdc448ac62193cd9f4648",
    "b654aa3a53b71a9862ddffaa6d43b7fb33885fe19e73d0f671af8f518806001f",
    "0e1c7b643f757eb43175201a47c758bdb12f0bc9212123e6623235ac32a92581",
];

#[derive(clap::Args)]
pub struct Args {
    /// Add the official XGBoost 3.4.1 shared library.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Score both source and restaurant tests after validation.
    #[arg(long)]
    include_test: bool,
    /// Replay published probabilities offline, or give a local run folder.
    #[arg(long, num_args=0..=1, default_missing_value="benchmarks/results", conflicts_with_all=["xgboost","include_test"])]
    archive: Option<PathBuf>,
}

fn settings(trees: bool) -> Value {
    let mut v = json!({
        "source_sha256": SHA256, "labels":LABELS, "seeds":SEEDS, "text_only":true,
        "selection":"lowest mean validation log loss", "min_train_df":2,
        "encodings":ENCODINGS, "terms_sha256": TERMS, "width":WIDTH,
        "epochs":12, "optimizer":"online AdaGrad", "initial_accumulator":0.01,
        "logistic":{"learning_rate":0.10},
        "relu32":{"learning_rate":0.03,"hidden":32,"active_inputs":[9,48]},
        "threads":1,
    });
    if trees {
        v["trees"] = json!({"xgboost":"3.4.1","booster":"gbtree","tree_method":"hist","device":"cpu",
            "objective":"binary:logistic","eta":0.2,"max_depth":6,"max_rounds":200,"patience":25,
            "selection_metric":"logloss","absent":"missing","subsample":1,"boost_from_average":1});
    }
    v
}

#[derive(Serialize, Deserialize)]
pub(super) struct Encoded {
    pub process: Timing,
    pub matrix: Value,
    pub active_histogram: Vec<usize>,
    pub tokens: usize,
    pub known_tokens: usize,
    pub without_words: usize,
    pub csr_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Input {
    pub source: Value,
    pub rows: usize,
    pub encodings: Vec<Encoded>,
    labels_sha256: String,
    groups_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Study {
    settings: Value,
    workers: BTreeMap<String, String>,
    pub preparation: Vec<Timing>,
    pub inputs: BTreeMap<String, Input>,
    pub fits: BTreeMap<String, Vec<Fit>>,
    pub scores: BTreeMap<String, Value>,
    pub selected: String,
    trace_sha256: String,
}

impl Input {
    fn check(&self, split: usize) -> Result<()> {
        let n = self.rows;
        let raw = [1227, 412, 361, 1000][split];
        let s = &self.source;
        ensure!(
            n == [1227, 412, 361, 999][split]
                && s["rows"] == n
                && s["raw_rows"] == raw
                && s["blocked"] == raw - n
                && s["sha256"].as_str().is_some_and(valid_hash)
                && valid_hash(&self.labels_sha256)
                && valid_hash(&self.groups_sha256)
                && self.encodings.len() == 2,
            "wrong split counts or hashes"
        );
        let profiles = self
            .encodings
            .iter()
            .map(|e| {
                (
                    &e.csr_sha256,
                    e.tokens,
                    e.known_tokens,
                    e.without_words,
                    &e.active_histogram,
                )
            })
            .collect::<Vec<_>>();
        let fields = serde_json::to_vec(&(s, &self.labels_sha256, &self.groups_sha256, profiles))?;
        ensure!(
            crate::install::sha256(fields.as_slice())? == INPUTS[split],
            "changed {} inputs or coverage",
            NAMES[split]
        );
        let words = &self.encodings[0];
        for (i, e) in self.encodings.iter().enumerate() {
            e.process.check()?;
            let width = WIDTH[i];
            let m = &e.matrix;
            let h = &e.active_histogram;
            ensure!(
                h.len() <= width + 1
                    && h.iter().all(|&k| k <= n)
                    && h.iter().sum::<usize>() == n
                    && e.without_words == words.active_histogram[0]
                    && h[0] <= e.without_words
                    && e.known_tokens <= e.tokens
                    && e.tokens <= 4096 * n
                    && (e.known_tokens, e.tokens) == (words.known_tokens, words.tokens)
                    && valid_hash(&e.csr_sha256)
            );
            let nnz = h.iter().enumerate().map(|(i, k)| i * k).sum::<usize>();
            ensure!(
                m["rows"] == n
                    && m["columns"] == width
                    && m["nonzero"] == nnz
                    && m["dense_bytes"] == 4 * width * n
                    && [4, 8]
                        .into_iter()
                        .any(|b| m["sparse_bytes"] == 8 * nnz + b * (n + 1))
                    && m["density"]
                        .as_f64()
                        .is_some_and(|v| (v - nnz as f64 / (width * n) as f64).abs() < 1e-12),
                "changed {} matrix",
                ENCODINGS[i]
            );
        }
        Ok(())
    }
}

fn frozen(dir: &Path, s: &Study) -> Result<()> {
    let path = dir.join("native-sentiment-validation.json");
    ensure!(digest(&path)? == VALIDATION, "changed validation record");
    let first: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(
        first.inputs.len() == 2
            && first.scores.len() == 1
            && first.settings == s.settings
            && first.scores.get("validation") == s.scores.get("validation")
            && first.selected == s.selected
    );
    for (i, name) in NAMES[..2].iter().enumerate() {
        first.inputs[*name].check(i)?;
    }
    for enc in ENCODINGS {
        ensure!(first.fits[enc].len() == s.fits[enc].len());
        for (a, b) in first.fits[enc].iter().zip(&s.fits[enc]) {
            a.matches_validation(b).with_context(|| enc)?;
        }
    }
    Ok(())
}

pub(super) fn manifest(dir: &Path) -> Result<Study> {
    let file = dir.join(FILE);
    if dir == Path::new("benchmarks/results") {
        ensure!(
            digest(&file)? == AUDITED,
            "published sentiment evidence changed"
        );
    }
    Ok(serde_json::from_value(read_json(&file)?)?)
}

pub(super) fn verified(dir: &Path) -> Result<(Study, Value)> {
    let s = manifest(dir)?;
    let trees = s.workers.contains_key("trees");
    let n = s.inputs.len();
    ensure!(
        (n == 2 || n == 4)
            && s.settings == settings(trees)
            && s.scores.len() == n - 1
            && s.fits.len() == 2
            && s.preparation.len() == n / 2
            && s.workers.len() == if trees { 4 } else { 2 }
    );
    for key in ["prepare", "topics", "trees", "xgboost"]
        .into_iter()
        .take(s.workers.len())
    {
        ensure!(s.workers.get(key).is_some_and(|h| valid_hash(h)));
    }
    for t in &s.preparation {
        t.check()?;
    }
    for (i, &encoding) in ENCODINGS.iter().enumerate() {
        let fits = s.fits.get(encoding).context("missing encoding")?;
        ensure!(fits.len() == 3 * methods(trees).len());
        for (j, f) in fits.iter().enumerate() {
            ensure!(
                f.method == methods(trees)[j / 3]
                    && f.seed == SEEDS[j % 3]
                    && f.exports.len() == n - 1
            );
            f.check(Task::Sentiment(WIDTH[i]))?;
        }
    }
    let path = dir.join(TRACE);
    ensure!(digest(&path)? == s.trace_sha256, "changed sentiment trace");
    let trace = trace::read(&path)?;
    ensure!(trace.len() == n);
    let mut explorer = json!({"seeds":SEEDS,"splits":{}});
    for (i, (split, rows)) in NAMES.iter().zip(&trace).enumerate() {
        let input = s.inputs.get(*split).context("missing split")?;
        input.check(i)?;
        rows.check(&s, split)?;
        if i == 0 {
            continue;
        }
        let scores = rows.summarize(&s, split)?;
        explorer["splits"][*split] = rows.breakdown(&s, &scores)?;
        ensure!(
            s.scores.get(*split).is_some_and(|v| same(v, &scores)),
            "wrong {split} scores"
        );
        if i == 1 {
            ensure!(
                scores["selected"] == s.selected,
                "incorrect validation selection"
            );
        }
    }
    if dir == Path::new("benchmarks/results") {
        frozen(dir, &s)?;
    }
    Ok((s, explorer))
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::run(args.xgboost.as_deref(), args.include_test)?,
    };
    let (s, _) = verified(&dir)?;
    println!(
        "1,227 training sentences · 1,168 words or 3,477 word + triple columns · selected on validation: {}",
        s.selected
    );
    for name in NAMES.iter().skip(1).take(s.scores.len()) {
        let scores = &s.scores[*name];
        println!(
            "{name} · {} rows · log loss ↓ / accuracy ↑ / macro F1 ↑",
            s.inputs[*name].rows
        );
        let show = |key: &str, v: &Value| {
            println!(
                "  {key}: {:.5} / {:.2}% / {:.5}",
                v["log_loss"].as_f64().unwrap(),
                100. * v["accuracy"].as_f64().unwrap(),
                v["macro_f1"].as_f64().unwrap()
            )
        };
        show("prior", &scores["prior"]);
        for enc in ENCODINGS {
            for group in s.fits[enc].as_chunks::<3>().0 {
                let id = format!("{enc}/{}", group[0].method);
                show(&id, &scores["models"][&id]["mean"]);
            }
        }
    }
    Ok(())
}
