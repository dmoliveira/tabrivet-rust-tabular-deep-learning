//! Compare a small Cartesian grid on a fixed training/validation split.
//! Each trial gets the same seeds and each fit owns its normal run directory.
use crate::{
    Config, Task,
    config::{self, Model, Training},
    data::Inputs,
    storage, train,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

const MAX_FITS: usize = 256;

/// Lists are crossed in declaration order. Omitted axes inherit the base
/// recipe. If `seeds` is absent, the base recipe's seed is used once.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub seeds: Option<Vec<u64>>,
    pub width: Option<Vec<usize>>,
    pub blocks: Option<Vec<usize>>,
    pub batch_size: Option<Vec<usize>>,
    pub learning_rate: Option<Vec<f64>>,
    pub weight_decay: Option<Vec<f64>>,
    pub dropout: Option<Vec<f64>>,
    pub label_smoothing: Option<Vec<f64>>,
    /// Each entry is a full weight vector, in class ID order.
    pub class_weights: Option<Vec<Vec<f32>>>,
}

#[derive(Debug, Serialize)]
pub struct SeedResult {
    pub seed: u64,
    pub best_epoch: u32,
    pub score: f64,
    pub model: PathBuf,
}

/// Averages are over the best validation epoch of each independent fit.
#[derive(Debug, Serialize)]
pub struct Trial {
    pub number: usize,
    pub model: Model,
    /// Resolved settings using the first declared seed.
    pub training: Training,
    pub runs: Vec<SeedResult>,
    pub mean_score: f64,
    /// Population standard deviation over seeds, not a confidence interval.
    pub stddev: f64,
}

#[derive(Debug, Serialize)]
pub struct TuningReport {
    pub inputs: Inputs,
    /// Smaller is better, including `1 - ndcg_at_10` for ranking.
    pub metric: &'static str,
    pub selected_config: PathBuf,
    /// First predeclared seed of the winning trial, never the best seed.
    pub selected_model: PathBuf,
    /// Best mean first. Ties keep grid order.
    pub leaderboard: Vec<Trial>,
    /// Peak RAM of the process across the search, not a per-trial estimate.
    #[serde(flatten)]
    pub memory: crate::ProcessMemory,
}

fn distinct<T: PartialEq>(name: &str, axis: &[T]) -> Result<()> {
    ensure!(!axis.is_empty(), "{name} cannot be empty");
    ensure!(axis.len() <= MAX_FITS, "grid exceeds {MAX_FITS} fits");
    for (i, v) in axis.iter().enumerate() {
        ensure!(!axis[..i].contains(v), "duplicate {name} value");
    }
    Ok(())
}

type Settings = (Model, Training);

fn expand<T: Clone + PartialEq>(
    trials: &mut Vec<Settings>,
    seeds: usize,
    name: &str,
    axis: Option<&[T]>,
    set: impl Fn(&mut Settings, T),
) -> Result<()> {
    let Some(axis) = axis else { return Ok(()) };
    distinct(name, axis)?;
    ensure!(
        trials.len() * seeds * axis.len() <= MAX_FITS,
        "grid exceeds {MAX_FITS} fits"
    );
    for base in std::mem::take(trials) {
        for value in axis {
            let mut candidate = base.clone();
            set(&mut candidate, value.clone());
            trials.push(candidate);
        }
    }
    Ok(())
}

impl Grid {
    /// Read a YAML or TOML grid. The base recipe supplies all data paths.
    pub fn load(path: &Path) -> Result<Self> {
        config::read_settings(path)
    }

    fn candidates(&self, config: &Config, seeds: &[u64]) -> Result<Vec<Settings>> {
        config.validate()?;
        distinct("seeds", seeds)?;
        // Reject oversized vectors before copying them across other axes.
        if let Some(axis) = &self.class_weights {
            ensure!(
                axis.iter()
                    .all(|w| w.len() == config.schema.classes.unwrap_or(2)),
                "class_weights requires one weight per class ID"
            );
        }
        let n = seeds.len();
        let mut trials = vec![(config.model, config.training.clone())];
        expand(&mut trials, n, "width", self.width.as_deref(), |v, x| {
            v.0.width = x
        })?;
        expand(&mut trials, n, "blocks", self.blocks.as_deref(), |v, x| {
            v.0.blocks = x
        })?;
        expand(
            &mut trials,
            n,
            "batch_size",
            self.batch_size.as_deref(),
            |v, x| v.1.batch_size = x,
        )?;
        expand(
            &mut trials,
            n,
            "learning_rate",
            self.learning_rate.as_deref(),
            |v, x| v.1.learning_rate = x,
        )?;
        expand(
            &mut trials,
            n,
            "weight_decay",
            self.weight_decay.as_deref(),
            |v, x| v.1.weight_decay = x,
        )?;
        expand(
            &mut trials,
            n,
            "dropout",
            self.dropout.as_deref(),
            |v, x| v.1.dropout = x,
        )?;
        expand(
            &mut trials,
            n,
            "label_smoothing",
            self.label_smoothing.as_deref(),
            |v, x| v.1.label_smoothing = x,
        )?;
        expand(
            &mut trials,
            n,
            "class_weights",
            self.class_weights.as_deref(),
            |v, x| v.1.class_weights = Some(x),
        )?;
        ensure!(
            trials.len() * n > 1,
            "provide at least two settings or seeds"
        );
        for (model, training) in &trials {
            training.validate(&config.schema, *model)?;
        }
        Ok(trials)
    }

    /// Run one fit at a time within the recipe's thread budget. Interrupts
    /// preserve the active checkpoint and prevent selection on partial results.
    pub fn run(
        &self,
        base: &Config,
        path: &Path,
        interrupt: Option<&AtomicBool>,
    ) -> Result<TuningReport> {
        let seeds = self
            .seeds
            .as_deref()
            .unwrap_or(std::slice::from_ref(&base.training.seed));
        let candidates = self.candidates(base, seeds)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(path)
            .with_context(|| format!("choose a new tuning directory: {}", path.display()))?;
        let mut config = base.clone();
        config.data.train = config.data.train.canonicalize()?;
        config.data.validation = config.data.validation.canonicalize()?;
        let mut inputs: Option<Inputs> = None;
        let mut leaderboard = Vec::with_capacity(candidates.len());
        for (i, (model, mut training)) in candidates.into_iter().enumerate() {
            let number = i + 1;
            config.model = model;
            config.training.clone_from(&training);
            let mut runs = Vec::with_capacity(seeds.len());
            for &seed in seeds {
                config.training.seed = seed;
                let run = path.join(format!("trial-{number:03}/seed-{seed}"));
                let fit = train::train(
                    &config,
                    &run,
                    None,
                    train::Options {
                        interrupt,
                        ..Default::default()
                    },
                )
                .with_context(|| format!("trial {number}, seed {seed}"))?;
                ensure!(
                    fit.status != train::Status::Paused,
                    "tuning interrupted, checkpoint at {}",
                    run.display()
                );
                ensure!(
                    *inputs.get_or_insert_with(|| fit.inputs.clone()) == fit.inputs,
                    "tuning inputs changed between fits"
                );
                let best = fit.best.context("missing validation score")?;
                runs.push(SeedResult {
                    seed,
                    best_epoch: best.epoch,
                    score: best.metrics.score(),
                    model: fit.best_model.context("missing best model")?,
                });
            }
            let mean_score = runs.iter().map(|r| r.score).sum::<f64>() / seeds.len() as f64;
            let variance = runs
                .iter()
                .map(|r| (r.score - mean_score).powi(2))
                .sum::<f64>()
                / seeds.len() as f64;
            training.seed = seeds[0];
            leaderboard.push(Trial {
                number,
                model,
                training,
                runs,
                mean_score,
                stddev: variance.sqrt(),
            });
        }
        leaderboard.sort_by(|a, b| a.mean_score.total_cmp(&b.mean_score));
        let winner = &leaderboard[0];
        config.model = winner.model;
        config.training.clone_from(&winner.training);
        let report = TuningReport {
            inputs: inputs.context("empty tuning grid")?,
            metric: match config.schema.task {
                Task::Binary | Task::Multiclass => "log_loss",
                Task::Regression => "rmse",
                Task::Poisson => "mean_deviance",
                Task::Quantile => "pinball",
                Task::Ranking => "1 - ndcg_at_10",
            },
            selected_config: path.join("selected.yaml"),
            selected_model: winner.runs[0].model.clone(),
            leaderboard,
            memory: crate::ProcessMemory::capture(),
        };
        config.write_new(&report.selected_config)?;
        storage::atomic(&path.join("report.json"), false, |file| {
            Ok(serde_json::to_writer_pretty(file, &report)?)
        })?;
        Ok(report)
    }
}

/// Select settings by the mean validation score over a fixed list of seeds.
pub fn tune(config: &Config, grid: &Grid, run: impl AsRef<Path>) -> Result<TuningReport> {
    grid.run(config, run.as_ref(), None)
}
