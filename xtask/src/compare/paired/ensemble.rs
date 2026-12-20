//! Compare a fixed deployment seed with a mean of independent predictions.
//! The manifest stores identity, timings and the validation lock; replay
//! derives all reported scores from the exact prediction exports.
pub(crate) mod categories;
pub(crate) mod class_speed;
mod collect;
mod design;
pub(in crate::compare) mod member_grid;
mod quality;
mod requests;
pub(crate) mod scratch;
mod service;
pub(crate) mod shared;
pub(crate) mod speed;
pub(crate) mod temperature;
pub(crate) mod weighted;

use super::{
    SEEDS, digest, engines, exports,
    fit::{self, Engine, Objective, Plan},
    hash, inputs, scoring_splits,
};
use crate::{
    compare::{atlas::Timing, document},
    install::sha256,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-ensemble.json";
const TRACE: &str = "ensemble.csv.gz";
const PROTOCOL: &str = "8253a8c51382dc1109f8acf135155677becd02ad24e2b9dadde43412c04928b5";
const AUDITED: &str = "a27221485c5cdeada1e2253d1f03d94c4b3a63ad932d78e912a7ebd759866f6b";
const DATASETS: [Dataset; 3] = [Dataset::Airfoil, Dataset::Spam, Dataset::Digits];

#[derive(clap::Args)]
pub struct Args {
    /// Also fit three references per task with the official 3.4.1 library.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Export held-out predictions only after all validation choices are locked.
    #[arg(long)]
    include_test: bool,
    /// Use the published archive or a local run directory instead of training.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS,
        conflicts_with_all=["xgboost", "include_test"])]
    archive: Option<PathBuf>,
    /// Print exact scores, validation decisions and paired costs.
    #[arg(long, requires = "archive", conflicts_with_all = ["include_test", "xgboost"])]
    json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Dataset {
    Airfoil,
    Spam,
    Digits,
}

impl Dataset {
    fn key(self) -> &'static str {
        match self {
            Self::Airfoil => "airfoil",
            Self::Spam => "spam",
            Self::Digits => "digits",
        }
    }

    fn source(self) -> PathBuf {
        Path::new("examples").join(self.key())
    }

    fn target(self) -> &'static str {
        match self {
            Self::Airfoil => "scaled_spl_db",
            Self::Spam => "spam",
            Self::Digits => "class",
        }
    }

    fn classes(self) -> usize {
        match self {
            Self::Airfoil => 0,
            Self::Spam => 2,
            Self::Digits => 10,
        }
    }

    fn channels(self) -> usize {
        match self {
            Self::Airfoil => 10,
            Self::Spam => 114,
            Self::Digits => 128,
        }
    }

    fn schedule(self, trees: bool) -> impl Iterator<Item = Case> {
        SEEDS.into_iter().flat_map(move |seed| {
            engines(trees).map(move |engine| Case {
                dataset: self,
                seed,
                engine,
                shared: false,
            })
        })
    }

    fn mean_path(self, root: &Path, split: &str) -> PathBuf {
        root.join(self.key()).join(format!("mean-{split}.csv"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    dataset: Dataset,
    seed: u64,
    engine: Engine,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    shared: bool,
}

impl Plan for Case {
    fn objective(self) -> Objective {
        match self.dataset.classes() {
            0 => Objective::Regression,
            n => Objective::Classification(n),
        }
    }
    fn engine(self) -> Engine {
        self.engine
    }
    fn seed(self) -> u64 {
        self.seed
    }
    fn features(self) -> usize {
        self.dataset.channels()
    }

    fn folder(self, root: &Path) -> PathBuf {
        let dir = root.join(self.dataset.key());
        if self.shared {
            dir.join("shared")
        } else {
            dir.join(format!("{:?}-{}", self.engine, self.seed))
        }
    }

    fn native_settings(self) -> Value {
        let (epochs, patience, batch, shuffle, threads) = match self.dataset {
            Dataset::Airfoil => (200, 25, 32, 32, 1),
            Dataset::Spam => (30, 5, 64, 64, 1),
            Dataset::Digits => (40, 6, 128, 16, 2),
        };
        let mut settings = json!({"epochs":epochs, "patience":patience, "batch_size":batch,
            "shuffle_batches":shuffle, "threads":threads, "device":"cpu",
            "learning_rate":0.003, "weight_decay":0.01, "checkpoint_steps":1000});
        if self.dataset == Dataset::Spam {
            settings["dropout"] = json!(0.1);
            settings["clip_norm"] = json!(1.);
        }
        settings
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    process: Timing,
    csv_sha256: String,
    csv_bytes: usize,
}

type Fit = fit::Fit<Case, Export>;

// A map would silently accept conflicting duplicate decisions.
#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Choices {
    #[serde(rename = "TabRivet")]
    native: bool,
    #[serde(rename = "XGBoost", skip_serializing_if = "Option::is_none")]
    trees: Option<bool>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Experiment {
    dataset: Dataset,
    design: design::Design,
    fits: Vec<Fit>,
    means: BTreeMap<String, Export>,
    selected_mean: Choices,
    serving: Vec<service::Run>,
}

impl Experiment {
    fn members(&self, engine: Engine) -> Result<[&Fit; 3]> {
        let [a, b, c] = SEEDS.map(|seed| {
            self.fits
                .iter()
                .find(|f| f.case.engine == engine && f.case.seed == seed)
                .context("missing seed")
        });
        Ok([a?, b?, c?])
    }

    fn exports<'a>(
        &'a self,
        root: &'a Path,
        split: &'static str,
    ) -> impl Iterator<Item = (PathBuf, &'a Export)> + 'a {
        self.fits
            .iter()
            .map(move |f| {
                (
                    f.case.folder(root).join(format!("{split}.csv")),
                    &f.exports[split],
                )
            })
            .chain(std::iter::once((
                self.dataset.mean_path(root, split),
                &self.means[split],
            )))
    }

    fn check(&self, trees: bool, test: bool, local: Option<&Path>) -> Result<()> {
        let d = self.dataset;
        ensure!(
            self.fits.iter().map(|f| f.case).eq(d.schedule(trees)),
            "wrong seed schedule"
        );
        ensure!(
            self.design == design::build(d, test)?,
            "different training or scoring matrices"
        );
        let mut ids = BTreeSet::new();
        for f in &self.fits {
            f.check_selection(local)?;
            if let Some(hash) = &f.content_sha256 {
                ensure!(ids.insert(hash), "repeated native member");
            }
        }
        for exports in self.fits.iter().map(|f| &f.exports).chain([&self.means]) {
            ensure!(exports.len() == 1 + usize::from(test));
            for split in scoring_splits(test) {
                let e = exports.get(split).context("missing export")?;
                e.process.check()?;
                ensure!(e.csv_bytes > 0 && super::valid_hash(&e.csv_sha256));
            }
        }
        if let Some(root) = local {
            collect::check_files(root, self)?;
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    protocol_sha256: String,
    include_test: bool,
    workers_sha256: Value,
    selection_sha256: String,
    trace_sha256: String,
    experiments: Vec<Experiment>,
}

fn lock(experiments: &[Experiment], workers: &Value) -> Value {
    let choices: Vec<_> = experiments
        .iter()
        .map(|ex| {
            let members: Vec<_> = ex.fits.iter().map(|f| {
                json!({
                    "case": f.case, "selected": f.selected, "model": f.model_sha256,
                    "content": f.content_sha256, "validation": f.exports["validation"].csv_sha256,
                    "history": f.validation_loss
                })
            }).collect();
            json!({"dataset":ex.dataset, "selected_mean":ex.selected_mean,
            "recipe":ex.design.recipe_sha256, "train":ex.design.splits["train"],
            "validation":ex.design.splits["validation"],"members":members,
            "mean":ex.means["validation"].csv_sha256})
        })
        .collect();
    json!({"protocol":PROTOCOL,"workers":workers,"choices":choices})
}

fn protocol() -> Result<()> {
    ensure!(
        digest(Path::new("benchmarks/ensemble-protocol.md"))? == PROTOCOL,
        "changed ensemble protocol"
    );
    Ok(())
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Value> {
    visit(root, |_, _, _| Ok(()))
}

// Let follow-up scoring studies borrow the original decimal exports only
// after all split, selection, prediction and serving checks for that task.
fn visit(
    root: &Path,
    mut accept: impl FnMut(&Experiment, &BTreeMap<&str, Vec<u8>>, &super::Labels) -> Result<()>,
) -> Result<Value> {
    protocol()?;
    let file = root.join(FILE);
    let local = (root != Path::new(RESULTS)).then_some(root);
    if local.is_none() {
        ensure!(
            digest(&file)? == AUDITED,
            "changed published ensemble study"
        );
    }
    let study: Study = document(&file)?;
    let workers = &study.workers_sha256;
    let trees = workers.get("xgboost").is_some();
    let mut keys = vec!["cli"];
    if trees {
        keys.extend(["trees", "xgboost"]);
    }
    let test = study.include_test;
    ensure!(
        study.protocol_sha256 == PROTOCOL
            && study.experiments.iter().map(|e| e.dataset).eq(DATASETS)
            && workers.as_object().is_some_and(|m| m.len() == keys.len())
            && keys.iter().all(|&k| hash(&workers[k]))
            && (local.is_some() || (trees && test)),
        "wrong ensemble study"
    );
    for ex in &study.experiments {
        ex.check(trees, test, local)?;
    }
    if let Some(dir) = local {
        let measurements: Value = document(dir.join("processes.json"))?;
        ensure!(
            measurements == collect::processes(&study.experiments),
            "process measurements differ from collection"
        );
    }
    let frozen = lock(&study.experiments, workers);
    ensure!(
        sha256(serde_json::to_vec_pretty(&frozen)?.as_slice())? == study.selection_sha256
            && (local.is_none() || digest(&root.join("selected.json"))? == study.selection_sha256),
        "changed validation lock"
    );
    let mut reader = exports::Reader::open(&root.join(TRACE), &study.trace_sha256)?;
    let mut seen = BTreeSet::new();
    let mut reports = Vec::new();
    for ex in &study.experiments {
        let d = ex.dataset;
        let (_, labels) = inputs(&d.source(), test, d.target())?;
        let mut data = BTreeMap::new();
        for split in scoring_splits(test) {
            let rows = labels[split].values.len();
            for (path, e) in ex.exports(root, split) {
                let id = &e.csv_sha256;
                if local.is_some() {
                    ensure!(digest(&path)? == *id, "changed {}", path.display());
                }
                if seen.insert(id) {
                    let raw = reader.bytes(id, e.csv_bytes, rows, d.classes())?;
                    data.insert(id.as_str(), raw);
                }
                ensure!(
                    data.get(id.as_str())
                        .is_some_and(|v| v.len() == e.csv_bytes),
                    "conflicting prediction identity"
                );
            }
        }
        let (mut scores, choice) = quality::analyze(ex, &data, &labels, trees, test)?;
        ensure!(choice == ex.selected_mean, "changed validation choice");
        scores["serving"] = Value::Array(service::verify(ex, &data)?);
        accept(ex, &data, &labels)?;
        reports.push(scores);
    }
    reader.finish()?;
    Ok(
        json!({"datasets":reports,"selection_sha256":study.selection_sha256,
        "include_test":test, "xgboost":trees}),
    )
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(root) => root,
        None => collect::run(args.xgboost.as_deref(), args.include_test)?,
    };
    let report = verified(&dir)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        quality::print(&report)?;
    }
    Ok(())
}
