//! Train-only numerical ramps and equal-width controls. Each design is
//! reconstructed from the original samples before trusting any score.
mod collect;
mod design;
pub(crate) mod projection;
mod report;
mod spill;
mod trace;

use super::{
    SEEDS, digest,
    fit::{self, Engine, Objective, Plan},
    hash, matrix_path, serve, width,
};
use crate::compare::{atlas::Timing, document};
use anyhow::{Context, Result, ensure};
use design::Design;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-piecewise.json";
const TRACE: &str = "piecewise.csv.gz";
const CALLS: &str = "piecewise-calls.jsonl.gz";
const PROTOCOL: &str = "0e500dfc75a4a7b14cd795189b61d8a85b2d91ca7b2990efa84e13927fd58e6d";
const AUDITED: &str = "eb0220220b8faea3e4b7f967f1ecbf9dde53dd0a2d10777ba99a0d18435243fc";
const DATASETS: [Dataset; 3] = [Dataset::Airfoil, Dataset::Abalone, Dataset::Bank];
const DESIGNS: [Encoding; 5] = [
    Encoding::Scalar,
    Encoding::Pad5,
    Encoding::Ramp5,
    Encoding::Pad9,
    Encoding::Ramp9,
];

#[derive(clap::Args)]
pub struct Args {
    /// Also fit the official XGBoost 3.4.1 shared library.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Export test predictions for every design after locking all validation choices.
    #[arg(long)]
    include_test: bool,
    /// Replay the published evidence, or verify a local run including the original files.
    #[arg(long, num_args = 0..=1, default_missing_value = RESULTS,
        conflicts_with_all = ["include_test", "xgboost"])]
    archive: Option<PathBuf>,
    /// Emit the verified per-seed scores, paired deltas, decisions and costs as JSON.
    #[arg(long, requires = "archive")]
    json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Dataset {
    Airfoil,
    Abalone,
    Bank,
}

impl Dataset {
    fn key(self) -> &'static str {
        match self {
            Self::Airfoil => "airfoil",
            Self::Abalone => "abalone",
            Self::Bank => "bank",
        }
    }

    fn features(self) -> &'static [&'static str] {
        match self {
            Self::Airfoil => &[
                "angle_deg",
                "chord_m",
                "velocity_m_s",
                "displacement_m",
                "frequency_hz",
            ],
            Self::Abalone => &[
                "length", "diameter", "height", "whole", "shucked", "viscera", "shell",
            ],
            Self::Bank => &["prior_calls", "previous", "age"],
        }
    }

    fn categories(self) -> &'static [&'static str] {
        match self {
            Self::Airfoil => &[],
            Self::Abalone => &["sex"],
            Self::Bank => &[
                "job",
                "marital",
                "education",
                "default",
                "housing",
                "loan",
                "contact",
                "poutcome",
            ],
        }
    }

    fn target(self) -> &'static str {
        match self {
            Self::Airfoil => "scaled_spl_db",
            Self::Abalone => "rings",
            Self::Bank => "subscribed",
        }
    }

    fn classes(self) -> usize {
        if self == Self::Bank { 2 } else { 0 }
    }

    fn metrics(self) -> &'static [&'static str] {
        match self {
            Self::Airfoil => &["rmse", "mae", "sweep_rmse"],
            Self::Abalone => &["rmse", "mae"],
            Self::Bank => &["log_loss", "average_precision", "roc_auc", "brier_score"],
        }
    }

    fn width(self, encoding: Encoding) -> usize {
        let base = match self {
            Self::Airfoil => 10,
            Self::Abalone => 19,
            Self::Bank => 60,
        };
        base + encoding.bins().map_or(2 * encoding.pads(), |b| b - 1)
    }

    fn batch(self) -> usize {
        match self {
            Self::Airfoil => 32,
            Self::Abalone => 64,
            Self::Bank => 128,
        }
    }

    fn shuffle(self) -> usize {
        if self == Self::Airfoil { 32 } else { 16 }
    }

    fn blocks(self) -> usize {
        if self == Self::Airfoil { 2 } else { 1 }
    }

    fn cases(self, trees: bool, seed: u64, reverse_designs: bool, tree_first: bool) -> Vec<Case> {
        let mut order = DESIGNS;
        if reverse_designs {
            order.reverse();
        }
        let mut cases = Vec::new();
        for encoding in order {
            let mut engines = [Engine::TabRivet, Engine::XGBoost];
            if tree_first {
                engines.reverse();
            }
            for engine in engines {
                if engine == Engine::TabRivet || (trees && encoding.pads() == 0) {
                    cases.push(Case {
                        dataset: self,
                        encoding,
                        engine,
                        seed,
                    });
                }
            }
        }
        cases
    }

    fn schedule(self, trees: bool) -> impl Iterator<Item = Case> {
        SEEDS
            .into_iter()
            .flat_map(move |seed| self.cases(trees, seed, seed == 7, false))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Encoding {
    Scalar,
    Pad5,
    Ramp5,
    Pad9,
    Ramp9,
}

impl Encoding {
    fn key(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Pad5 => "pad5",
            Self::Ramp5 => "ramp5",
            Self::Pad9 => "pad9",
            Self::Ramp9 => "ramp9",
        }
    }

    fn pads(self) -> usize {
        match self {
            Self::Pad5 => 2,
            Self::Pad9 => 4,
            _ => 0,
        }
    }

    fn bins(self) -> Option<usize> {
        match self {
            Self::Ramp5 => Some(5),
            Self::Ramp9 => Some(9),
            _ => None,
        }
    }

    fn control(self) -> Option<Self> {
        match self {
            Self::Ramp5 => Some(Self::Pad5),
            Self::Ramp9 => Some(Self::Pad9),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    dataset: Dataset,
    encoding: Encoding,
    engine: Engine,
    seed: u64,
}

impl Case {
    fn inputs(self, root: &Path) -> PathBuf {
        root.join(self.dataset.key()).join(self.encoding.key())
    }

    fn recipe(self, root: &Path) -> PathBuf {
        self.inputs(root).join(format!("seed-{}.toml", self.seed))
    }

    fn config(self, design: &Design) -> Result<String> {
        let mut schema = design.profile["schema"].clone();
        schema
            .as_object_mut()
            .context("missing schema")?
            .remove("classes");
        Ok(toml::to_string(&json!({
            "version":1, "schema":schema, "model":design.profile["model"],
            "data":{"train":"train.csv", "validation":"validation.csv"},
            "training":self.settings()
        }))?)
    }
}

impl Plan for Case {
    fn objective(self) -> Objective {
        match self.dataset {
            Dataset::Bank => Objective::Classification(2),
            _ => Objective::Regression,
        }
    }
    fn engine(self) -> Engine {
        self.engine
    }
    fn seed(self) -> u64 {
        self.seed
    }
    fn features(self) -> usize {
        self.dataset.width(self.encoding)
    }
    fn folder(self, root: &Path) -> PathBuf {
        self.inputs(root)
            .join(format!("{:?}-{}", self.engine, self.seed))
    }
    fn native_settings(self) -> Value {
        let d = self.dataset;
        let (epochs, patience) = match d {
            Dataset::Airfoil => (200, 25),
            Dataset::Abalone => (40, 8),
            Dataset::Bank => (40, 6),
        };
        json!({"epochs":epochs, "patience":patience, "batch_size":d.batch(),
            "shuffle_batches":d.shuffle(), "checkpoint_steps":1000, "device":"cpu",
            "learning_rate":0.003, "weight_decay":0.01, "threads":1})
    }
}

type Score = BTreeMap<String, f64>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    process: Timing,
    csv_sha256: String,
    csv_bytes: usize,
    score: Score,
}

type Fit = fit::Fit<Case, Export>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Experiment {
    dataset: Dataset,
    designs: BTreeMap<Encoding, Design>,
    fits: Vec<Fit>,
    choices: BTreeMap<Engine, Encoding>,
}

fn engines(trees: bool) -> impl Iterator<Item = Engine> {
    std::iter::once(Engine::TabRivet).chain(trees.then_some(Engine::XGBoost))
}

impl Experiment {
    fn fit(&self, case: Case) -> Result<&Fit> {
        self.fits
            .iter()
            .find(|f| f.case == case)
            .with_context(|| format!("missing {case:?}"))
    }

    fn paired(&self, engine: Engine, encoding: Encoding) -> Result<[&Fit; 3]> {
        let [a, b, c] = SEEDS.map(|seed| {
            self.fit(Case {
                dataset: self.dataset,
                encoding,
                engine,
                seed,
            })
        });
        Ok([a?, b?, c?])
    }

    fn choose(&self, trees: bool) -> Result<BTreeMap<Engine, Encoding>> {
        let mut choices = BTreeMap::new();
        let metric = self.dataset.metrics()[0];
        for engine in engines(trees) {
            let mut best = f64::INFINITY;
            for encoding in DESIGNS.into_iter().filter(|e| e.pads() == 0) {
                let mut sum = 0.;
                for fit in self.paired(engine, encoding)? {
                    sum += fit
                        .exports
                        .get("validation")
                        .and_then(|e| e.score.get(metric))
                        .context("missing validation metric")?;
                }
                if sum / 3. < best {
                    best = sum / 3.;
                    choices.insert(engine, encoding);
                }
            }
            ensure!(best.is_finite(), "no finite validation loss");
        }
        Ok(choices)
    }

    fn check(&self, local: Option<&Path>, trees: bool, test: bool) -> Result<()> {
        let d = self.dataset;
        ensure!(
            self.designs.len() == DESIGNS.len()
                && self.fits.iter().map(|f| f.case).eq(d.schedule(trees)),
            "wrong {d:?} schedule"
        );
        for encoding in DESIGNS {
            let design = self.designs.get(&encoding).context("missing design")?;
            ensure!(
                *design == design::build(d, encoding, test, None)?
                    && design.inputs == width(&design.profile)?,
                "changed {d:?} {encoding:?} inputs"
            );
        }
        for f in &self.fits {
            f.check_selection(local)?;
            ensure!(f.exports.len() == 1 + usize::from(test));
            for split in scoring_splits(test) {
                let export = f.exports.get(split).context("missing prediction export")?;
                export.process.check()?;
                ensure!(
                    export.score.len() == d.metrics().len()
                        && d.metrics().iter().all(|&k| export
                            .score
                            .get(k)
                            .is_some_and(|n| n.is_finite() && *n >= 0.))
                );
            }
        }
        ensure!(
            self.choices == self.choose(trees)?,
            "validation choice changed for {d:?}"
        );
        if let Some(root) = local {
            collect::check_files(root, self)?;
        }
        Ok(())
    }
}

fn scoring_splits(test: bool) -> impl Iterator<Item = &'static str> {
    std::iter::once("validation").chain(test.then_some("test"))
}

fn selection(experiments: &[Experiment], workers: &Value) -> Value {
    // Recompute the lock even on machines without the original run folder.
    let mut validation = json!(experiments);
    for ex in validation.as_array_mut().unwrap() {
        for design in ex["designs"].as_object_mut().unwrap().values_mut() {
            design["splits"].as_object_mut().unwrap().remove("test");
        }
        for fit in ex["fits"].as_array_mut().unwrap() {
            fit["exports"].as_object_mut().unwrap().remove("test");
        }
    }
    json!({"protocol_sha256":PROTOCOL, "workers_sha256":workers, "experiments":validation})
}

fn requests<'a>(
    root: &Path,
    experiments: &'a [Experiment],
    trees: bool,
) -> Result<Vec<serve::Request<'a, Case>>> {
    let mut requests = Vec::new();
    for ex in experiments {
        for round in 1..=3 {
            for case in ex.dataset.cases(trees, 42, round == 2, round == 2) {
                let fit = ex.fit(case)?;
                let data = &ex.designs[&case.encoding].splits["validation"];
                requests.push(serve::Request {
                    case,
                    round,
                    rows: serde_json::from_value(data["rows"].clone())?,
                    input: matrix_path(&case.inputs(root), "validation"),
                    input_sha256: data["matrix_sha256"].as_str().context("missing matrix")?,
                    model_sha256: &fit.model_sha256,
                    validation_sha256: &fit.exports["validation"].csv_sha256,
                });
            }
        }
    }
    Ok(requests)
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
    spill: spill::Spill,
}

fn protocol() -> Result<()> {
    ensure!(
        digest(Path::new("benchmarks/piecewise-protocol.md"))? == PROTOCOL,
        "changed protocol"
    );
    Ok(())
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Value> {
    protocol()?;
    let local = (root != Path::new(RESULTS)).then_some(root);
    let file = root.join(FILE);
    if local.is_none() {
        ensure!(digest(&file)? == AUDITED, "changed piecewise manifest");
    }
    let study: Study = document(&file)?;
    let workers = &study.workers_sha256;
    let trees = workers.get("xgboost").is_some();
    let mut keys = vec!["cli", "response"];
    if trees {
        keys.extend(["trees", "xgboost"]);
    }
    ensure!(
        study.version == 1
            && study.protocol_sha256 == PROTOCOL
            && study.experiments.iter().map(|ex| ex.dataset).eq(DATASETS)
            && workers.as_object().is_some_and(|m| m.len() == keys.len())
            && keys.iter().all(|&k| hash(&workers[k]))
            && (local.is_some() || (trees && study.include_test)),
        "unexpected piecewise protocol"
    );
    for ex in &study.experiments {
        ex.check(local, trees, study.include_test)?;
    }
    let lock = selection(&study.experiments, workers);
    ensure!(
        crate::install::sha256(serde_json::to_vec_pretty(&lock)?.as_slice())?
            == study.selection_sha256
            && (local.is_none() || digest(&root.join("selected.json"))? == study.selection_sha256),
        "validation lock changed"
    );
    let replies = trace::verify(root, &study, local.is_some())?;
    let trials = serve::verify(
        &root.join(CALLS),
        &study.calls_sha256,
        requests(root, &study.experiments, trees)?,
        &replies,
    )?;
    study.spill.verify(local)?;
    report::summary(&study, trees, &trials)
}

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(root) => root,
        None => collect::run(args.xgboost.as_deref(), args.include_test)?,
    };
    let report = verified(&root)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        Ok(())
    } else {
        report::print(&report)
    }
}
