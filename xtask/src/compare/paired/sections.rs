//! Compare two training objectives on one fixed set of visitor histories.
//! See benchmarks/sections-protocol.md for the predeclared comparisons.
mod collect;
mod design;
mod trace;

use super::{SEEDS, digest, hash, read_json, tree_config, valid_hash};
use crate::compare::atlas::Timing;
use anyhow::{Context, Result, ensure};
use design::{Design, sha};
use flate2::bufread::GzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
};
use trace::Score;

const K: usize = 17;
const WIDTH: usize = 8 + (K + 2) * 5;
const FILE: &str = "native-sections.json";
const TRACE: &str = "sections.bin.gz";
const RESULTS: &str = "benchmarks/results";
const PROTOCOL: &str = "e66b57f6a318366f2575b8a8d6889955476ba2f940a2fed44eb6e6992a2b212c";
const AUDITED: &str = "eff740610755b6d13d8db8787407dc9772865cde9ece786665d18adcd65d38f6";

#[derive(clap::Args)]
pub struct Args {
    /// Official XGBoost 3.4.1 library. Omit for native Rust alone.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// After all models are frozen, also export and score test predictions.
    #[arg(long)]
    include_test: bool,
    /// Verify predictions instead of training. Supply a local run directory to check full files.
    #[arg(long, num_args = 0..=1, default_missing_value = RESULTS, conflicts_with_all = ["xgboost", "include_test"])]
    archive: Option<PathBuf>,
    /// Show loss and top-three changes within each fifth-click section.
    #[arg(long)]
    by_section: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::compare) enum Engine {
    TabRivet,
    XGBoost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(in crate::compare) enum Policy {
    Visitor,
    Section,
    Unit,
}

impl Policy {
    fn column(self) -> Option<&'static str> {
        match self {
            Self::Visitor => None,
            Self::Section => Some("section_weight"),
            Self::Unit => Some("unit"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Case {
    pub engine: Engine,
    pub policy: Policy,
    pub seed: u64,
}

impl Case {
    fn recipe(self, root: &Path) -> PathBuf {
        root.join(format!("{:?}-{}.yaml", self.policy, self.seed))
    }

    fn folder(self, root: &Path) -> PathBuf {
        root.join(format!("{:?}-{:?}-{}", self.engine, self.policy, self.seed))
    }

    fn model(self, root: &Path) -> PathBuf {
        self.folder(root).join(match self.engine {
            Engine::TabRivet => "best.safetensors",
            Engine::XGBoost => "trees.ubj",
        })
    }

    fn settings(self) -> Value {
        let mut settings = if self.engine == Engine::TabRivet {
            json!({"batch_size":512, "shuffle_batches":16, "checkpoint_steps":1000,
                "device":"cpu", "epochs":16, "learning_rate":0.003, "patience":3,
                "threads":1, "weight_decay":0.01})
        } else {
            tree_config(K)
        };
        settings["seed"] = json!(self.seed);
        if let Some(name) = self.policy.column() {
            settings["weight_column"] = json!(name);
        }
        settings
    }
}

fn cases(trees: bool) -> Vec<Case> {
    let mut cases = Vec::new();
    for engine in [Engine::TabRivet, Engine::XGBoost] {
        if !trees && engine == Engine::XGBoost {
            break;
        }
        for seed in SEEDS {
            let mut order = [Policy::Visitor, Policy::Section];
            if seed == 7 {
                order.reverse();
            }
            cases.extend(order.map(|policy| Case {
                engine,
                policy,
                seed,
            }));
        }
        cases.push(Case {
            engine,
            policy: Policy::Unit,
            seed: 42,
        });
    }
    cases
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Export {
    pub process: Timing,
    pub csv_sha256: String,
    pub trace_sha256: String,
    pub score: Score,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Fit {
    pub case: Case,
    pub settings: Value,
    pub process: Timing,
    pub selected: usize,
    pub validation_loss: Vec<f64>,
    pub model_bytes: u64,
    pub model_sha256: String,
    pub content_sha256: Option<String>,
    pub exports: BTreeMap<String, Export>,
}

impl Fit {
    fn check_selection(&self, local: Option<&Path>) -> Result<()> {
        self.process.check()?;
        let native = self.case.engine == Engine::TabRivet;
        let (max, patience) = if native { (16, 3) } else { (2000, 50) };
        ensure!(
            self.model_bytes > 0
                && valid_hash(&self.model_sha256)
                && self.content_sha256.is_some() == native
                && self.content_sha256.as_deref().is_none_or(valid_hash)
                && self.settings == self.case.settings()
                && (1..=max).contains(&self.validation_loss.len()),
            "changed model or settings"
        );
        let mut best = 0;
        for (i, &loss) in self.validation_loss.iter().enumerate() {
            ensure!(loss.is_finite() && loss >= 0. && i - best <= patience);
            if loss < self.validation_loss[best] {
                best = i;
            }
        }
        ensure!(
            self.selected == best + 1
                && self.validation_loss.len() == max.min(self.selected + patience),
            "selection or patience mismatch"
        );
        if let Some(dir) = local {
            let model = self.case.model(dir);
            ensure!(
                model.metadata()?.len() == self.model_bytes && digest(&model)? == self.model_sha256
            );
        }
        Ok(())
    }

    fn check_control(&self, fits: &[Fit]) -> Result<()> {
        if self.case.policy == Policy::Unit {
            let key = Case {
                policy: Policy::Visitor,
                ..self.case
            };
            let base = fits
                .iter()
                .find(|f| f.case == key)
                .context("missing visitor fit")?;
            ensure!(
                self.selected == base.selected
                    && self.validation_loss == base.validation_loss
                    && self.content_sha256 == base.content_sha256
                    && (self.content_sha256.is_some() || self.model_sha256 == base.model_sha256)
                    && self.exports.iter().all(|(split, export)| base
                        .exports
                        .get(split)
                        .is_some_and(|v| v.csv_sha256 == export.csv_sha256
                            && v.trace_sha256 == export.trace_sha256)),
                "unit-weight control changed {:?} seed 42",
                self.case.engine
            );
        }
        Ok(())
    }

    fn check_validation(&self) -> Result<()> {
        let loss = self.exports["validation"].score.visitors.log_loss;
        let tol = if self.case.engine == Engine::TabRivet {
            1e-10
        } else {
            2e-6
        };
        let selected = self.validation_loss[self.selected - 1];
        ensure!(
            (loss - selected).abs() < tol,
            "exported validation loss {loss} differs from selected {selected}"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Study {
    version: u8,
    protocol_sha256: String,
    workers_sha256: Value,
    pub design: Value,
    pub include_test: bool,
    pub fits: Vec<Fit>,
    trace_sha256: String,
}

pub(in crate::compare) fn mean(values: [f64; 3]) -> f64 {
    values.iter().sum::<f64>() / 3.
}

impl Study {
    pub(in crate::compare) fn fits(&self, engine: Engine, policy: Policy) -> Result<[&Fit; 3]> {
        let fits: Vec<_> = self
            .fits
            .iter()
            .filter(|f| f.case.engine == engine && f.case.policy == policy)
            .collect();
        let [a, b, c] = fits[..] else {
            anyhow::bail!("expected three paired fits")
        };
        ensure!([a.case.seed, b.case.seed, c.case.seed] == SEEDS);
        Ok([a, b, c])
    }

    fn print_groups(&self, split: &str, engine: Engine) -> Result<()> {
        let a = self.fits(engine, Policy::Visitor)?;
        let b = self.fits(engine, Policy::Section)?;
        println!("{engine:?} · {split} · mean over 3 seeds · Section minus Visitor");
        println!("Fifth click · scored visitors · log loss ↓ · change ↓ · top-3 change (pp) ↑");
        for (i, group) in a[0].exports[split].score.groups.iter().enumerate() {
            let name = self.design["sections"][i]
                .as_str()
                .context("missing section")?;
            let groups = |fits: [&Fit; 3]| fits.map(|f| f.exports[split].score.groups[i]);
            let left = groups(a);
            let right = groups(b);
            let before = mean(left.map(|g| g.log_loss));
            let after = mean(right.map(|g| g.log_loss));
            let hits = mean(std::array::from_fn(|j| {
                right[j].hits as f64 - left[j].hits as f64
            }));
            println!(
                "{name} · {} · {before:.5} → {after:.5} · {:+.5} · {:+.3}",
                group.rows,
                after - before,
                100. * hits / group.rows as f64
            );
        }
        Ok(())
    }
}

fn scoring_splits(test: bool) -> impl Iterator<Item = &'static str> {
    std::iter::once("validation").chain(test.then_some("test"))
}

pub(in crate::compare) fn verified(dir: &Path) -> Result<Study> {
    let published = dir == Path::new(RESULTS);
    let file = dir.join(FILE);
    if published {
        ensure!(digest(&file)? == AUDITED, "changed MSNBC section archive");
    }
    let study: Study = serde_json::from_value(read_json(&file)?)?;
    let workers = &study.workers_sha256;
    let trees = workers.get("trees").is_some();
    ensure!(
        study.version == 1
            && study.protocol_sha256 == PROTOCOL
            && digest(Path::new("benchmarks/sections-protocol.md"))? == PROTOCOL
            && hash(&workers["cli"])
            && workers
                .as_object()
                .is_some_and(|m| m.len() == if trees { 3 } else { 1 })
            && (!trees || (hash(&workers["xgboost"]) && hash(&workers["trees"])))
            && (!published || (trees && study.include_test)),
        "unexpected section study"
    );
    let mut design = Design::new()?;
    if study.include_test {
        design.add_test()?;
    }
    ensure!(
        study.design == design.info,
        "changed design, section counts or weights"
    );
    let expected = cases(trees);
    ensure!(study.fits.len() == expected.len(), "wrong fit count");
    if !published {
        design.check_files(dir, trees)?;
        let mut before = json!({"workers_sha256":workers, "fits":study.fits});
        for (i, &case) in expected.iter().enumerate() {
            before["fits"][i]["exports"] = json!({});
            if case.engine == Engine::TabRivet {
                ensure!(
                    fs::read_to_string(case.recipe(dir))? == design.yaml(case.seed, case.policy)?,
                    "changed recipe for {case:?}"
                );
            }
        }
        ensure!(
            read_json(&dir.join("selected.json"))? == before,
            "fit changed since selection"
        );
    }
    let path = dir.join(TRACE);
    ensure!(digest(&path)? == study.trace_sha256, "changed trace");
    let mut stream = GzDecoder::new(BufReader::new(fs::File::open(path)?));
    for (case, fit) in expected.into_iter().zip(&study.fits) {
        ensure!(fit.case == case && fit.exports.len() == 1 + usize::from(study.include_test));
        fit.check_selection((!published).then_some(dir))?;
        for split in scoring_splits(study.include_test) {
            let export = fit.exports.get(split).context("missing split")?;
            export.process.check()?;
            let rows = &design.splits[split].rows;
            let mut bytes = vec![0; rows.len() * trace::BYTES];
            stream.read_exact(&mut bytes)?;
            ensure!(valid_hash(&export.csv_sha256) && sha(&bytes) == export.trace_sha256);
            if !published {
                let path = case.folder(dir).join(format!("{split}.csv"));
                ensure!(
                    digest(&path)? == export.csv_sha256 && trace::encode(&path, rows)? == bytes,
                    "prediction CSV mismatch for {case:?} {split}"
                );
            }
            export.score.check(&Score::read(&bytes, rows)?)?;
        }
        fit.check_validation()?;
        fit.check_control(&study.fits)?;
    }
    ensure!(
        stream.read(&mut [0])? == 0 && stream.into_inner().fill_buf()?.is_empty(),
        "extra trace data"
    );
    Ok(study)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::run(args.xgboost.as_deref(), args.include_test)?,
    };
    let study = verified(&dir)?;
    for split in scoring_splits(study.include_test) {
        println!(
            "{split}: section / visitor log loss ↓ · visitor top-3 ↑ · selected epoch or round"
        );
        for fit in &study.fits {
            let s = &fit.exports[split].score;
            let Case {
                engine,
                policy,
                seed,
            } = fit.case;
            println!(
                "{engine:?} {policy:?} {seed}: {:.6} / {:.6} · {:.3}% · {}",
                s.section_loss,
                s.visitors.log_loss,
                100. * s.visitors.hits as f64 / s.visitors.rows as f64,
                fit.selected
            );
        }
        if args.by_section {
            for engine in [Engine::TabRivet, Engine::XGBoost] {
                if study.fits.iter().any(|f| f.case.engine == engine) {
                    study.print_groups(split, engine)?;
                }
            }
        }
    }
    Ok(())
}
