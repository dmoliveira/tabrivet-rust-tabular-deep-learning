//! Matched repeat-purchase classifiers. The split generator, manual
//! preprocessor and SDK transforms run independently of the replay code.
mod collect;
mod design;
pub(in crate::compare) mod serve;
mod trace;

pub(in crate::compare) use super::fit::Engine;
use super::{
    SEEDS, digest,
    fit::{self, Objective, Plan},
    hash, matrix_path, read_json,
};
use crate::compare::atlas::Timing;
use anyhow::{Context, Result, ensure};
use design::Design;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-hash-buckets.json";
const TRACE: &str = "hash-buckets.csv.gz";
const CALLS: &str = "hash-buckets-calls.jsonl.gz";
const PROTOCOL: &str = "5e9b780bdcc0c9cf94ef2115f8e794fe5d81c3ffc07a83cbdbad92953406a55f";
const AUDITED: &str = "5b4ea51c6c767a25907311cecd979decb66348337e345b61a361e8c87088989b";
const WIDTHS: [usize; 3] = [0, 256, 1024];
const PREVIOUS: &str = "327e0358a92f5ad9b427ff79bc41b4c624b29d952a257b5c3440695447a2fccb";

#[derive(clap::Args)]
pub struct Args {
    /// Also train and time the official XGBoost 3.4.1 shared library.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Check the exact profiles with an earlier TabRivet release binary.
    #[arg(long)]
    previous: Option<PathBuf>,
    /// Also score the final 61 days after locking both validation choices.
    #[arg(long)]
    include_test: bool,
    /// Recompute scores and costs without training. Pass a run directory for full artifact checks.
    #[arg(long, num_args = 0..=1, default_missing_value = RESULTS,
        conflicts_with_all = ["xgboost", "previous", "include_test"])]
    archive: Option<PathBuf>,
}

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Case {
    pub engine: Engine,
    pub buckets: usize,
    pub seed: u64,
    pub manual: bool,
}

impl Case {
    fn native(buckets: usize, seed: u64) -> Self {
        Self {
            engine: Engine::TabRivet,
            buckets,
            seed,
            manual: false,
        }
    }

    fn design(self) -> String {
        match (self.manual, self.buckets) {
            (_, 0) => "base".into(),
            (false, n) => format!("hash_{n}"),
            (true, n) => format!("manual_{n}"),
        }
    }

    pub(in crate::compare) fn name(self) -> String {
        format!("{:?}-{}-{}", self.engine, self.design(), self.seed)
    }

    fn inputs(self, root: &Path, test: bool) -> PathBuf {
        if self.manual {
            if test {
                root.join(format!("{}-test", self.design()))
            } else {
                root.join(format!("{}-{}", self.design(), self.seed))
            }
        } else {
            root.join(if test { "held" } else { "raw" })
        }
    }

    fn recipe(self, root: &Path) -> PathBuf {
        self.inputs(root, false)
            .join(format!("{}.yaml", self.name()))
    }

    fn matrices(self, root: &Path) -> PathBuf {
        root.join(format!("matrix-{}", self.buckets))
    }
}

impl Plan for Case {
    fn objective(self) -> Objective {
        Objective::Classification(2)
    }
    fn engine(self) -> Engine {
        self.engine
    }
    fn seed(self) -> u64 {
        self.seed
    }
    fn features(self) -> usize {
        if self.buckets == 0 {
            4
        } else {
            self.buckets + 6
        }
    }
    fn folder(self, root: &Path) -> PathBuf {
        root.join(self.name())
    }
}

fn engines(trees: bool) -> impl Iterator<Item = Engine> {
    std::iter::once(Engine::TabRivet).chain(trees.then_some(Engine::XGBoost))
}

fn cases(trees: bool) -> Vec<Case> {
    let mut cases = Vec::new();
    for engine in engines(trees) {
        for seed in SEEDS {
            let mut widths = WIDTHS;
            if seed == 7 {
                widths.reverse();
            }
            for buckets in widths {
                let case = Case {
                    engine,
                    ..Case::native(buckets, seed)
                };
                let control = Case {
                    manual: true,
                    ..case
                };
                if engine == Engine::TabRivet && buckets > 0 {
                    cases.extend(if seed == 7 {
                        [control, case]
                    } else {
                        [case, control]
                    });
                } else {
                    cases.push(case);
                }
            }
        }
    }
    cases
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Score {
    pub log_loss: f64,
    pub average_precision: f64,
    pub roc_auc: f64,
    pub brier_score: f64,
}

impl Score {
    pub(in crate::compare) fn values(self) -> [f64; 4] {
        [
            self.log_loss,
            self.average_precision,
            self.roc_auc,
            self.brier_score,
        ]
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Export {
    pub process: Timing,
    pub csv_bytes: usize,
    pub csv_sha256: String,
    pub score: Score,
}

pub(in crate::compare) type Fit = fit::Fit<Case, Export>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Study {
    version: u8,
    protocol_sha256: String,
    workers_sha256: Value,
    pub design: Value,
    pub include_test: bool,
    pub controls: Value,
    pub preparation: BTreeMap<String, Timing>,
    pub fits: Vec<Fit>,
    pub choices: BTreeMap<String, usize>,
    selection_sha256: String,
    trace_sha256: String,
    calls_sha256: String,
}

impl Study {
    fn trees(&self) -> bool {
        self.workers_sha256.get("xgboost").is_some()
    }

    pub(in crate::compare) fn fit(&self, case: Case) -> Result<&Fit> {
        self.fits
            .iter()
            .find(|f| f.case == case)
            .with_context(|| format!("missing {case:?}"))
    }

    pub(in crate::compare) fn paired(
        &self,
        engine: Engine,
        buckets: usize,
        manual: bool,
    ) -> Result<[&Fit; 3]> {
        let [a, b, c] = SEEDS.map(|seed| {
            self.fit(Case {
                engine,
                buckets,
                seed,
                manual,
            })
        });
        Ok([a?, b?, c?])
    }

    fn choose(&self) -> Result<BTreeMap<String, usize>> {
        let mut choices = BTreeMap::new();
        for engine in engines(self.trees()) {
            let mut best = f64::INFINITY;
            for n in WIDTHS {
                let mut loss = 0.;
                for fit in self.paired(engine, n, false)? {
                    loss += fit
                        .exports
                        .get("validation")
                        .context("missing validation")?
                        .score
                        .log_loss;
                }
                if loss / 3. < best {
                    best = loss / 3.;
                    choices.insert(format!("{engine:?}"), n);
                }
            }
        }
        Ok(choices)
    }

    // This record is written before generating the final window. Recreate it
    // from the archive to check that no checkpoint or validation export changed.
    fn selection(&self) -> Value {
        let mut fits = json!(self.fits);
        for fit in fits.as_array_mut().unwrap() {
            fit["exports"].as_object_mut().unwrap().remove("test");
        }
        json!({"protocol_sha256":self.protocol_sha256,"workers_sha256":self.workers_sha256,
            "choices":self.choices,"fits":fits})
    }

    fn check_controls(&self, test: bool) -> Result<()> {
        for f in self.fits.iter().filter(|f| f.case.manual) {
            let native = self.fit(Case {
                manual: false,
                ..f.case
            })?;
            ensure!(
                f.validation_loss == native.validation_loss && f.selected == native.selected,
                "manual and native training disagree: {:?}",
                f.case
            );
            for split in scoring_splits(test) {
                let export = f.exports.get(split).context("missing manual predictions")?;
                let other = native
                    .exports
                    .get(split)
                    .context("missing native predictions")?;
                ensure!(
                    export.csv_sha256 == other.csv_sha256
                        && export.csv_bytes == other.csv_bytes
                        && export.score.values() == other.score.values(),
                    "manual and native exports differ: {:?} {split}",
                    f.case
                );
            }
        }
        Ok(())
    }

    pub(in crate::compare) fn recommend(&self, engine: Engine) -> Result<bool> {
        let n = self.choices[&format!("{engine:?}")];
        if n == 0 || !self.include_test {
            return Ok(false);
        }
        let base = self
            .paired(engine, 0, false)?
            .map(|f| f.exports["test"].score);
        let chosen = self
            .paired(engine, n, false)?
            .map(|f| f.exports["test"].score);
        let ap = |scores: [Score; 3]| scores.iter().map(|s| s.average_precision).sum::<f64>() / 3.;
        Ok(chosen
            .iter()
            .zip(base)
            .all(|(after, before)| after.log_loss < before.log_loss)
            && ap(chosen) >= ap(base))
    }
}

fn scoring_splits(test: bool) -> impl Iterator<Item = &'static str> {
    std::iter::once("validation").chain(test.then_some("test"))
}

fn check_files(root: &Path, design: &Design, fits: &[Fit]) -> Result<()> {
    for f in fits {
        let case = f.case;
        if case.engine == Engine::XGBoost {
            continue;
        }
        ensure!(fs::read_to_string(case.recipe(root))? == design.yaml(case)?);
        for &split in design.labels.keys() {
            let input = case
                .inputs(root, split == "test")
                .join(format!("{split}.csv"));
            ensure!(
                *design.csv(case, split) == digest(&input)?,
                "changed {}",
                input.display()
            );
            if case.seed == 42 && !case.manual {
                let dir = case.matrices(root);
                ensure!(
                    *design.matrix(case, split) == digest(&matrix_path(&dir, split))?
                        && design.info["splits"][split]["labels_f32le_sha256"]
                            == digest(&dir.join(format!("{split}.labels")))?,
                    "changed prepared matrix or labels"
                );
            }
        }
    }
    Ok(())
}

pub(in crate::compare) struct Replay {
    pub study: Study,
    pub calls: Vec<serve::Trial>,
    /// Validation probabilities for the harmonica and bunting, by CSV digest.
    pub example: BTreeMap<String, [f64; 2]>,
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Replay> {
    let local = (root != Path::new(RESULTS)).then_some(root);
    let file = root.join(FILE);
    if local.is_none() {
        ensure!(digest(&file)? == AUDITED, "changed repeat-purchase archive");
    }
    let study: Study = serde_json::from_value(read_json(&file)?)?;
    let workers = &study.workers_sha256;
    let trees = study.trees();
    let previous = workers.get("previous").is_some();
    let test = study.include_test;
    let mut names = vec!["cli", "response", "inputs", "repurchases"];
    if trees {
        names.extend(["trees", "xgboost"]);
    }
    if previous {
        names.push("previous");
    }
    ensure!(
        study.version == 1
            && study.protocol_sha256 == PROTOCOL
            && digest(Path::new("benchmarks/hash-buckets-protocol.md"))? == PROTOCOL
            && workers.as_object().is_some_and(|m| m.len() == names.len())
            && names.iter().all(|&key| hash(&workers[key]))
            && (local.is_some() || (trees && test && workers["previous"] == PREVIOUS))
            && study.controls == collect::controls(previous),
        "unexpected worker identities or controls"
    );
    let design = Design::new(test)?;
    ensure!(design.info == study.design, "changed Retail design");
    let expected = cases(trees);
    ensure!(
        study.fits.iter().map(|f| f.case).eq(expected),
        "wrong fit order"
    );
    let mut prep = 0;
    for f in &study.fits {
        f.check_selection(local)?;
        ensure!(f.exports.len() == 1 + usize::from(test));
        if f.case.manual {
            study
                .preparation
                .get(&f.case.name())
                .context("missing manual preparation")?
                .check()?;
            prep += 1;
            if test && f.case.seed == 42 {
                study
                    .preparation
                    .get(&format!("{}-test", f.case.design()))
                    .context("missing test preparation")?
                    .check()?;
                prep += 1;
            }
        }
    }
    ensure!(study.preparation.len() == prep);
    let prefix = trace::verify(root, &design, &study, local.is_some())?;
    study.check_controls(test)?;
    ensure!(
        study.choose()? == study.choices,
        "changed validation choice"
    );
    let lock = study.selection();
    ensure!(
        sha(&serde_json::to_vec_pretty(&lock)?) == study.selection_sha256,
        "changed selection lock"
    );
    if local.is_some() {
        check_files(root, &design, &study.fits)?;
        ensure!(digest(&root.join("selected.json"))? == study.selection_sha256);
        for n in WIDTHS {
            let case = Case::native(n, 42);
            ensure!(
                design.info["splits"]["validation"]["prefix_sha256"][case.design()]
                    == digest(&case.matrices(root).join("prefix.f32"))?,
                "changed validation prefix for {n} buckets"
            );
        }
    }
    let calls = serve::verify(root, &study, &prefix)?;
    let example = prefix
        .into_iter()
        .map(|(hash, scores)| (hash, design.example.map(|i| scores[i * 3 + 2])))
        .collect();
    Ok(Replay {
        study,
        calls,
        example,
    })
}

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(path) => path,
        None => collect::run(
            args.xgboost.as_deref(),
            args.previous.as_deref(),
            args.include_test,
        )?,
    };
    let Replay { study, calls, .. } = verified(&root)?;
    println!(
        "{} fits · {} timed calls · validation choices: {:?}",
        study.fits.len(),
        calls.len() * serve::N,
        study.choices
    );
    for engine in engines(study.trees()) {
        for split in scoring_splits(study.include_test) {
            println!(
                "{engine:?} · {split} · mean of 3 seeds · log loss ↓ / AP ↑ / ROC AUC ↑ / Brier ↓"
            );
            for n in WIDTHS {
                let scores = study
                    .paired(engine, n, false)?
                    .map(|f| f.exports[split].score.values());
                let [loss, ap, roc, brier] =
                    std::array::from_fn(|i| scores.iter().map(|row| row[i]).sum::<f64>() / 3.);
                println!("  {n:4} buckets: {loss:.6} / {ap:.6} / {roc:.6} / {brier:.6}");
            }
        }
        if study.include_test {
            println!("Recommend adding the key: {}", study.recommend(engine)?);
        }
    }
    serve::print(&calls);
    Ok(())
}
