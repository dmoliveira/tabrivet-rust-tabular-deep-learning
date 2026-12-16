//! Compare a small Cartesian grid on a fixed training/validation split.
//! Each trial gets the same seeds and each fit owns its normal run directory.
use crate::{
    Config, RankWeighting, Schema, TargetScaling, Task,
    config::{self, Model, Training},
    data::{HuberThreshold, Inputs, TrainingBuffers},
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
    /// Batches to mix per packed block, or complete queries for ranking.
    pub shuffle_batches: Option<Vec<usize>>,
    pub learning_rate: Option<Vec<f64>>,
    pub weight_decay: Option<Vec<f64>>,
    pub dropout: Option<Vec<f64>>,
    pub label_smoothing: Option<Vec<f64>>,
    /// Each entry is a full weight vector, in class ID order.
    pub class_weights: Option<Vec<Vec<f32>>>,
    /// Compare RankNet pair weights on the same queries and seeds.
    pub rank_weighting: Option<Vec<RankWeighting>>,
    /// Point regression target transforms, fitted on training data only.
    pub target_scaling: Option<Vec<TargetScaling>>,
    /// Regression thresholds in fitted target-scale units. Include `None`
    /// (YAML `null`) to compare with mean squared error on the same seeds.
    pub huber_delta: Option<Vec<Option<f64>>>,
    /// Alternative to `huber_delta`, in original target units. Either axis
    /// replaces the base loss; `None` within a list selects squared error.
    pub huber_cutoff: Option<Vec<Option<f64>>>,
    /// Absolute validation margins. Include zero to compare strict minima.
    pub min_delta: Option<Vec<f64>>,
    /// Each entry omits a group of named base inputs. Use `[]` as one
    /// entry to include the full feature set in the same comparison.
    pub drop_features: Option<Vec<Vec<String>>>,
}

#[derive(Debug, Serialize)]
pub struct SeedResult {
    pub seed: u64,
    /// One-based selected epoch, including the absolute margin rule.
    pub best_epoch: u32,
    /// Total passes, including any spent waiting for another improvement.
    pub completed_epochs: u32,
    pub score: f64,
    /// All validation metrics at this seed's selected epoch, in target units.
    pub metrics: crate::metrics::Metrics,
    /// Training, validation and checkpoint time, excluding input preflight.
    pub elapsed_seconds: f64,
    pub model: PathBuf,
}

/// Averages use the validation epoch selected by each independent fit.
#[derive(Debug, Serialize)]
pub struct Trial {
    pub number: usize,
    pub model: Model,
    /// Omitted numeric and categorical columns, in lexical order.
    pub drop_features: Vec<String>,
    /// How the training labels were centered and scaled for point regression.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_scaling: Option<TargetScaling>,
    /// Same resolved Huber threshold for every seed in this trial.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub huber: Option<HuberThreshold>,
    /// Resolved settings using the first declared seed.
    pub training: Training,
    /// Logical input budgets for this trial. Peak RAM is process-wide.
    pub buffers: TrainingBuffers,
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

#[derive(Clone)]
struct Settings {
    model: Model,
    training: Training,
    target_scaling: TargetScaling,
    drop_features: Vec<String>,
}

// Always project from the base schema, including when restoring the winner.
// A trial cannot add a label, group ID or any other undeclared column.
fn subset(base: &Schema, sorted: &[String]) -> Result<Schema> {
    let mut schema = base.clone();
    let keep = |name: &String| sorted.binary_search(name).is_err();
    schema.features.retain(keep);
    schema.piecewise_bins.retain(|name, _| keep(name));
    schema.categorical.retain(keep);
    schema.hash_buckets.retain(|name, _| keep(name));
    ensure!(
        schema.features.len() + schema.categorical.len() + sorted.len()
            == base.features.len() + base.categorical.len(),
        "drop_features requires unique names from the base feature columns"
    );
    if schema.categorical.is_empty() {
        schema.min_frequency = None;
    }
    Ok(schema)
}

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
        ensure!(
            self.huber_delta.is_none() || self.huber_cutoff.is_none(),
            "choose either huber_delta or huber_cutoff in a grid"
        );
        ensure!(
            self.huber_delta.is_none() || config.schema.task == Task::Regression,
            "huber_delta requires regression"
        );
        ensure!(
            self.huber_cutoff.is_none() || config.schema.task == Task::Regression,
            "huber_cutoff requires regression"
        );
        ensure!(
            self.target_scaling.is_none() || config.schema.task == Task::Regression,
            "target_scaling requires regression"
        );
        ensure!(
            self.rank_weighting.is_none() || config.schema.task == Task::Ranking,
            "rank_weighting requires ranking"
        );
        // Reject oversized vectors before copying them across other axes.
        if let Some(axis) = &self.class_weights {
            ensure!(
                axis.iter()
                    .all(|w| w.len() == config.schema.classes.unwrap_or(2)),
                "class_weights requires one weight per class ID"
            );
        }
        let n = seeds.len();
        let mut trials = vec![Settings {
            model: config.model,
            training: config.training.clone(),
            target_scaling: config.schema.target_scaling,
            drop_features: Vec::new(),
        }];
        expand(&mut trials, n, "width", self.width.as_deref(), |v, x| {
            v.model.width = x
        })?;
        expand(&mut trials, n, "blocks", self.blocks.as_deref(), |v, x| {
            v.model.blocks = x
        })?;
        expand(
            &mut trials,
            n,
            "batch_size",
            self.batch_size.as_deref(),
            |v, x| v.training.batch_size = x,
        )?;
        expand(
            &mut trials,
            n,
            "shuffle_batches",
            self.shuffle_batches.as_deref(),
            |v, x| v.training.shuffle_batches = x,
        )?;
        expand(
            &mut trials,
            n,
            "learning_rate",
            self.learning_rate.as_deref(),
            |v, x| v.training.learning_rate = x,
        )?;
        expand(
            &mut trials,
            n,
            "weight_decay",
            self.weight_decay.as_deref(),
            |v, x| v.training.weight_decay = x,
        )?;
        expand(
            &mut trials,
            n,
            "dropout",
            self.dropout.as_deref(),
            |v, x| v.training.dropout = x,
        )?;
        expand(
            &mut trials,
            n,
            "label_smoothing",
            self.label_smoothing.as_deref(),
            |v, x| v.training.label_smoothing = x,
        )?;
        expand(
            &mut trials,
            n,
            "class_weights",
            self.class_weights.as_deref(),
            |v, x| v.training.class_weights = Some(x),
        )?;
        expand(
            &mut trials,
            n,
            "rank_weighting",
            self.rank_weighting.as_deref(),
            |v, x| v.training.rank_weighting = x,
        )?;
        expand(
            &mut trials,
            n,
            "target_scaling",
            self.target_scaling.as_deref(),
            |v, x| v.target_scaling = x,
        )?;
        expand(
            &mut trials,
            n,
            "huber_delta",
            self.huber_delta.as_deref(),
            |v, x| {
                v.training.huber_delta = x;
                v.training.huber_cutoff = None;
            },
        )?;
        expand(
            &mut trials,
            n,
            "huber_cutoff",
            self.huber_cutoff.as_deref(),
            |v, x| {
                v.training.huber_cutoff = x;
                v.training.huber_delta = None;
            },
        )?;
        expand(
            &mut trials,
            n,
            "min_delta",
            self.min_delta.as_deref(),
            |v, x| v.training.min_delta = x,
        )?;
        if let Some(sets) = &self.drop_features {
            ensure!(sets.len() <= MAX_FITS, "grid exceeds {MAX_FITS} fits");
            let mut sets = sets.clone();
            for names in &mut sets {
                names.sort_unstable();
                subset(&config.schema, names)?.validate()?;
            }
            expand(&mut trials, n, "drop_features", Some(&sets), |v, x| {
                v.drop_features = x
            })?;
        }
        ensure!(
            trials.len() * n > 1,
            "provide at least two settings or seeds"
        );
        for trial in &trials {
            let mut schema = subset(&config.schema, &trial.drop_features)?;
            schema.target_scaling = trial.target_scaling;
            trial.training.validate(&schema, trial.model)?;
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
        for (i, trial) in candidates.into_iter().enumerate() {
            let Settings {
                model,
                mut training,
                target_scaling,
                drop_features,
            } = trial;
            let number = i + 1;
            config.model = model;
            config.schema = subset(&base.schema, &drop_features)?;
            config.schema.target_scaling = target_scaling;
            config.training.clone_from(&training);
            let mut runs = Vec::with_capacity(seeds.len());
            let mut huber = None;
            let mut buffers = None;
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
                ensure!(
                    *buffers.get_or_insert(fit.buffers) == fit.buffers,
                    "training input budgets changed between seeds"
                );
                if runs.is_empty() {
                    huber = fit.huber;
                } else {
                    ensure!(fit.huber == huber, "Huber threshold changed between seeds");
                }
                let best = fit.best.context("missing validation score")?;
                runs.push(SeedResult {
                    seed,
                    best_epoch: best.epoch,
                    completed_epochs: fit.completed_epochs,
                    score: best.metrics.score(),
                    metrics: best.metrics,
                    elapsed_seconds: fit.elapsed_seconds,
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
                drop_features,
                target_scaling: (config.schema.task == Task::Regression).then_some(target_scaling),
                huber,
                training,
                buffers: buffers.context("missing training input budgets")?,
                runs,
                mean_score,
                stddev: variance.sqrt(),
            });
        }
        leaderboard.sort_by(|a, b| a.mean_score.total_cmp(&b.mean_score));
        let winner = &leaderboard[0];
        config.model = winner.model;
        config.schema = subset(&base.schema, &winner.drop_features)?;
        if let Some(scaling) = winner.target_scaling {
            config.schema.target_scaling = scaling;
        }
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
/// Check total passes alongside quality when comparing stopping rules.
///
/// ```no_run
/// # fn main() -> anyhow::Result<()> {
/// use tabrivet::{Config, Grid, tune};
/// let config = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
/// let grid = Grid {
///     seeds: Some(vec![42, 7, 123]),
///     min_delta: Some(vec![0., 0.01]),
///     ..Default::default()
/// };
/// for trial in tune(&config, &grid, "runs/diners")?.leaderboard {
///     let passes: u32 = trial.runs.iter().map(|fit| fit.completed_epochs).sum();
///     println!("margin {}: {} passes, mean loss ↓ {:.6}",
///         trial.training.min_delta, passes, trial.mean_score);
/// }
/// # Ok(()) }
/// ```
pub fn tune(config: &Config, grid: &Grid, run: impl AsRef<Path>) -> Result<TuningReport> {
    grid.run(config, run.as_ref(), None)
}

#[cfg(test)]
#[test]
fn huber_axes_replace_rather_than_combine_thresholds() -> Result<()> {
    let mut base = Config::new(
        Schema::new(Task::Regression, "y", vec!["x".into()]),
        "train.csv",
        "validation.csv",
    );
    base.training.huber_cutoff = Some(1.);
    let mut grid = Grid {
        huber_delta: Some(vec![None, Some(0.25)]),
        ..Default::default()
    };
    let trials = grid.candidates(&base, &[42])?;
    assert!(trials.iter().all(|t| t.training.huber_cutoff.is_none()));
    assert_eq!(trials[0].training.huber_delta, None);
    assert_eq!(trials[1].training.huber_delta, Some(0.25));
    grid.huber_cutoff = Some(vec![Some(1.)]);
    assert!(grid.candidates(&base, &[42]).is_err());
    grid.huber_delta = None;
    grid.huber_cutoff = Some(vec![Some(1.), Some(1.)]);
    assert!(grid.candidates(&base, &[42]).is_err());
    base.training.huber_cutoff = None;
    base.schema.task = Task::Binary;
    grid.huber_cutoff = Some(vec![None]);
    assert!(grid.candidates(&base, &[42, 7]).is_err());
    Ok(())
}
