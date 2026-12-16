//! Paired RankNet study. Lock all validation choices together, then
//! score test queries. Published replay requires neither trainer.
mod collect;
pub(crate) mod ensemble;
pub(crate) mod ids;
pub(in crate::compare) mod keys;
pub(crate) mod map;
mod report;
mod serve;
mod trace;

pub(in crate::compare) use report::Summary;
pub(super) use trace::dcg;
pub(in crate::compare) use trace::{UniformPrefix, uniform_prefixes, validation_prefixes};

use super::{
    SEEDS, digest,
    fit::{self, Engine, Objective, Plan},
    hash, valid_hash,
};
use crate::compare::{atlas, document, rank_pairs};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const PROTOCOL: &str = "d122d9c0b5a376e7a4b1c6c7fa7ab39f728ffba566cca9dba001f44a264b4be5";
const AUDITED: &str = "2e0f48ca0ace0f144a85b728c467a6309437fce4fb66d94b79b58874b38d6d66";
const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-rank-weighting.json";
const TRACE: &str = "rank-weighting.jsonl.gz";
const CALLS: &str = "rank-weighting-calls.jsonl.gz";
const DATASETS: [Dataset; 3] = [Dataset::Retail, Dataset::Msweb, Dataset::Restaurants];

#[derive(clap::Args)]
pub struct Args {
    /// Also train and time the official XGBoost 3.4.1 shared library.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Also score test after freezing all validation choices.
    #[arg(long)]
    include_test: bool,
    /// Restrict a fresh comparison to one dataset.
    #[arg(long)]
    dataset: Option<Dataset>,
    /// Recompute from the ordered lists and request times. Pass a run
    /// directory to check the original models, matrices and CSVs as well.
    #[arg(long, num_args = 0..=1, default_missing_value = RESULTS,
          conflicts_with_all = ["dataset", "include_test", "xgboost"])]
    archive: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub(in crate::compare) enum Dataset {
    Retail,
    Msweb,
    Restaurants,
}

impl Dataset {
    pub(in crate::compare) fn key(self) -> &'static str {
        match self {
            Self::Retail => "retail",
            Self::Msweb => "msweb",
            Self::Restaurants => "restaurants",
        }
    }

    pub(in crate::compare) fn title(self) -> &'static str {
        match self {
            Self::Retail => "Retail",
            Self::Msweb => "Microsoft Web",
            Self::Restaurants => "Restaurants",
        }
    }

    pub(in crate::compare) fn width(self) -> usize {
        match self {
            Self::Retail => 12,
            Self::Msweb => 16,
            Self::Restaurants => 38,
        }
    }

    fn recipe(self) -> &'static str {
        match self {
            Self::Retail => "5ed5c37e7c00a0c29817f225397a7343d57485011e315ac0b77c002196ad8d84",
            Self::Msweb => "6b3a504e5e08dabcfd5f2d98f099c5fe847de7848d01e0df7a75c7adb5b28d40",
            Self::Restaurants => "d3a25186dcb58be0383ddf00988914a14b827aa365705a55cda0e54840b8c018",
        }
    }

    // Rows, all groups, groups with at least one positive grade.
    fn counts(self, split: &str) -> Result<(usize, usize, usize)> {
        Ok(match (self, split) {
            (Self::Retail, "train") => (241152, 1884, 1884),
            (Self::Retail, "validation") => (373760, 2920, 1161),
            (Self::Retail, "test") => (428928, 3351, 1521),
            (Self::Msweb, "train") => (184928, 5779, 5779),
            (Self::Msweb, "validation") => (989271, 3398, 3398),
            (Self::Msweb, "test") => (1004991, 3453, 3453),
            (Self::Restaurants, "train") => (610, 72, 72),
            (Self::Restaurants, "validation") => (238, 28, 23),
            (Self::Restaurants, "test") => (251, 28, 26),
            _ => anyhow::bail!("unknown split"),
        })
    }

    fn source(self) -> PathBuf {
        Path::new("examples").join(self.key())
    }

    fn columns(self) -> (&'static str, &'static str) {
        match self {
            Self::Retail => ("query", "bought"),
            Self::Msweb => ("visitor", "visited"),
            Self::Restaurants => ("diner", "rating"),
        }
    }

    fn cases(self, trees: bool) -> Vec<Case> {
        let mut cases = Vec::new();
        for seed in SEEDS {
            let mut modes = [Method::Uniform, Method::Swap];
            if seed == 7 {
                modes.reverse();
            }
            cases.extend(modes.map(|method| Case {
                dataset: self,
                method,
                seed,
            }));
        }
        if trees {
            cases.extend(SEEDS.map(|seed| Case {
                dataset: self,
                method: Method::XGBoost,
                seed,
            }));
        }
        cases
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::compare) enum Method {
    Uniform,
    Swap,
    XGBoost,
}

fn methods(trees: bool) -> impl Iterator<Item = Method> {
    [Method::Uniform, Method::Swap]
        .into_iter()
        .chain(trees.then_some(Method::XGBoost))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Case {
    pub dataset: Dataset,
    pub method: Method,
    pub seed: u64,
}

impl Case {
    fn name(self) -> String {
        format!("{:?}-{}", self.method, self.seed).to_lowercase()
    }

    fn yaml(self) -> Result<String> {
        let mut text =
            crate::compare::seeded_recipe(&self.dataset.source().join("ranking.yaml"), self.seed)?;
        if self.method == Method::Swap {
            let setting = "rank_weighting: ndcg_at_10";
            if self.dataset == Dataset::Restaurants {
                text = text.replace("training: {", &format!("training: {{{setting}, "));
            } else {
                text.push_str(&format!("\n  {setting}\n"));
            }
        }
        Ok(text)
    }
}

impl Plan for Case {
    fn objective(self) -> Objective {
        Objective::Ranking
    }
    fn engine(self) -> Engine {
        if self.method == Method::XGBoost {
            Engine::XGBoost
        } else {
            Engine::TabRivet
        }
    }
    fn seed(self) -> u64 {
        self.seed
    }
    fn features(self) -> usize {
        self.dataset.width()
    }
    fn folder(self, root: &Path) -> PathBuf {
        root.join(self.dataset.key()).join(self.name())
    }
    fn native_settings(self) -> Value {
        let (batch, shuffle, rate, max, patience, checkpoint) = match self.dataset {
            Dataset::Retail => (128, 64, 0.001, 10, 3, 1000),
            Dataset::Msweb => (32, 64, 0.001, 6, 2, 0),
            Dataset::Restaurants => (64, 16, 0.003, 25, 5, 1000),
        };
        let mut settings = json!({"batch_size":batch,"shuffle_batches":shuffle,
            "learning_rate":rate,"epochs":max,"patience":patience,"device":"cpu",
            "checkpoint_steps":checkpoint,"weight_decay":0.01,"threads":1});
        if self.method == Method::Swap {
            settings["rank_weighting"] = json!("ndcg_at_10");
        }
        settings
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    rows: usize,
    groups: usize,
    eligible: usize,
    csv_sha256: String,
    matrix_sha256: String,
    labels_sha256: String,
    groups_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Export {
    pub process: atlas::Timing,
    pub csv_sha256: String,
    csv_bytes: u64,
    pub stable: trace::Score,
    pub reversed: trace::Score,
    record_sha256: String,
}

pub(in crate::compare) type Fit = fit::Fit<Case, Export>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Experiment {
    pub dataset: Dataset,
    recipe_sha256: String,
    sources: BTreeMap<String, String>,
    profile: Value,
    inputs: BTreeMap<String, Input>,
    pub fits: Vec<Fit>,
    pub selected: Method,
    prefix_sha256: String,
}

impl Experiment {
    fn fit(&self, method: Method, seed: u64) -> Result<&Fit> {
        self.fits
            .iter()
            .find(|f| f.case.method == method && f.case.seed == seed)
            .context("missing ranking fit")
    }

    pub(in crate::compare) fn paired(&self, method: Method) -> Result<[&Fit; 3]> {
        let [a, b, c] = SEEDS.map(|seed| self.fit(method, seed));
        Ok([a?, b?, c?])
    }

    fn choose(&self) -> Result<Method> {
        let sum = |method| -> Result<f64> {
            SEEDS
                .iter()
                .map(|&seed| {
                    Ok(self
                        .fit(method, seed)?
                        .exports
                        .get("validation")
                        .context("missing validation")?
                        .stable
                        .ndcg)
                })
                .sum()
        };
        Ok(if sum(Method::Swap)? > sum(Method::Uniform)? {
            Method::Swap
        } else {
            Method::Uniform
        })
    }

    fn check(&self, local: Option<&Path>, trees: bool, test: bool) -> Result<()> {
        let d = self.dataset;
        ensure!(
            self.recipe_sha256 == d.recipe()
                && digest(&d.source().join("ranking.yaml"))? == d.recipe()
                && self.sources == atlas::compact_inputs(d.key(), test)?
                && super::width(&self.profile)? == d.width()
                && self.profile["schema"]["task"] == "ranking"
                && self.profile["model"] == json!({"width":16, "blocks":1})
                && valid_hash(&self.prefix_sha256)
                && self.inputs.len() == 2 + usize::from(test)
                && self.fits.iter().map(|f| f.case).eq(d.cases(trees)),
            "changed design for {d:?}"
        );
        for split in splits(test) {
            let input = self.inputs.get(split).context("missing ranking input")?;
            ensure!(
                (input.rows, input.groups, input.eligible) == d.counts(split)?
                    && [
                        &input.csv_sha256,
                        &input.matrix_sha256,
                        &input.groups_sha256,
                        &input.labels_sha256
                    ]
                    .iter()
                    .all(|s| valid_hash(s)),
                "invalid input {d:?} {split}"
            );
            if d == Dataset::Restaurants {
                ensure!(input.csv_sha256 == digest(&d.source().join(format!("{split}.csv")))?);
            }
        }
        for f in &self.fits {
            f.check_selection(local)?;
            ensure!(f.exports.len() == 1 + usize::from(test));
            for split in splits(test).skip(1) {
                let e = f.exports.get(split).context("missing export")?;
                e.process.check()?;
                ensure!(
                    valid_hash(&e.csv_sha256) && valid_hash(&e.record_sha256) && e.csv_bytes > 0
                );
                if split == "validation" {
                    ensure!(
                        (1. - e.stable.ndcg - f.validation_loss[f.selected - 1]).abs() < 1e-12,
                        "checkpoint loss differs from validation export for {:?}",
                        f.case
                    );
                }
            }
        }
        ensure!(self.selected == self.choose()?, "changed validation choice");
        if let Some(root) = local {
            collect::check_files(root, self)?;
        }
        Ok(())
    }
}

fn splits(test: bool) -> impl Iterator<Item = &'static str> {
    ["train", "validation"]
        .into_iter()
        .chain(test.then_some("test"))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    version: u8,
    protocol_sha256: String,
    workers_sha256: Value,
    include_test: bool,
    experiments: Vec<Experiment>,
    selection_sha256: String,
    trace_sha256: String,
    calls_sha256: String,
}

impl Study {
    fn trees(&self) -> bool {
        self.workers_sha256.get("xgboost").is_some()
    }

    // The test CSV, matrix and predictions need not exist to write this lock.
    fn selection(&self) -> Value {
        let mut experiments = json!(self.experiments);
        for ex in experiments.as_array_mut().unwrap() {
            ex["inputs"].as_object_mut().unwrap().remove("test");
            ex["sources"].as_object_mut().unwrap().remove("test.csv");
            for f in ex["fits"].as_array_mut().unwrap() {
                f["exports"].as_object_mut().unwrap().remove("test");
            }
        }
        json!({"protocol_sha256": self.protocol_sha256, "workers_sha256":self.workers_sha256, "experiments":experiments})
    }
}

fn manifest(root: &Path) -> Result<Study> {
    let file = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(digest(&file)? == AUDITED, "changed ranking archive");
    }
    document(file)
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Vec<Summary>> {
    let local = (root != Path::new(RESULTS)).then_some(root);
    let study = manifest(root)?;
    let trees = study.trees();
    let test = study.include_test;
    let mut keys = vec!["cli", "playbook", "response"];
    if trees {
        keys.extend(["trees", "xgboost"]);
    }
    ensure!(
        study.version == 1
            && study.protocol_sha256 == PROTOCOL
            && digest(Path::new("benchmarks/rank-weighting-protocol.md"))? == PROTOCOL
            && study
                .workers_sha256
                .as_object()
                .is_some_and(|m| m.len() == keys.len())
            && keys.iter().all(|&k| hash(&study.workers_sha256[k]))
            && (study.experiments.iter().map(|e| e.dataset).eq(DATASETS)
                || (local.is_some() && study.experiments.len() == 1))
            && (local.is_some() || (trees && test)),
        "unexpected ranking protocol"
    );
    if local.is_none() {
        rank_pairs::uniform()?;
    }
    for ex in &study.experiments {
        ex.check(local, trees, test)?;
    }
    ensure!(
        crate::install::sha256(serde_json::to_vec_pretty(&study.selection())?.as_slice())?
            == study.selection_sha256
            && (local.is_none() || digest(&root.join("selected.json"))? == study.selection_sha256),
        "validation lock changed"
    );
    let scores = trace::verify(root, &study, local.is_some())?;
    let trials = serve::verify(root, &study, &scores)?;
    study
        .experiments
        .into_iter()
        .zip(scores)
        .map(|(ex, scores)| report::summary(ex, scores, &trials, trees, test))
        .collect()
}

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(root) => root,
        None => collect::run(args)?,
    };
    for summary in verified(&root)? {
        summary.print();
    }
    Ok(())
}
