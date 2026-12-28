//! Compare a full or sampled Cartesian grid on a fixed training/validation split.
//! Each trial gets the same seeds. A larger sample can import completed
//! inference bundles and results without copying training checkpoints.
mod plan;
mod recovery;
use crate::{
    Config, RankWeighting, Schema, TargetScaling,
    config::{self, MAX_GRID as MAX_FITS, Model, Training, distinct},
    data::{HuberThreshold, Inputs, TrainingBuffers},
    storage,
};
use anyhow::{Context, Result, ensure};
pub use plan::{PlannedTrial, SamplingSummary, TrialSample, TuningPlan};
pub use recovery::{FitRecovery, TuningOptions, TuningOutcome, TuningPause};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

/// Lists are crossed in declaration order. Omitted axes inherit the base
/// recipe. If `seeds` is absent, the base recipe's seed is used once.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    /// Optional uniform sample without replacement. Omit to run every setting.
    pub sample: Option<TrialSample>,
    pub seeds: Option<Vec<u64>>,
    pub width: Option<Vec<usize>>,
    pub blocks: Option<Vec<usize>>,
    /// Compare one network with 2–32 jointly trained members on native CPU.
    /// Each count takes one fit per seed. For classification and point regression
    /// the shared model's validation score uses its mean prediction.
    // Omit absent axes from the serialized grid to preserve existing search IDs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_members: Option<Vec<usize>>,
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
    /// Epochs to wait for improvement. Zero disables early stopping.
    pub patience: Option<Vec<u32>>,
    /// Each entry replaces the full [`Schema::piecewise_bins`] map. Use
    /// `{}` for scalar inputs. Every named column must survive every
    /// `drop_features` setting. Knots are fitted only on training rows.
    #[serde(
        default,
        deserialize_with = "encoding_axis",
        skip_serializing_if = "Option::is_none"
    )]
    pub piecewise_bins: Option<Vec<BTreeMap<String, usize>>>,
    /// Each entry omits a group of named base inputs. Use `[]` as one
    /// entry to include the full feature set in the same comparison.
    pub drop_features: Option<Vec<Vec<String>>>,
}

// Apply the schema's duplicate-column check inside every map, before
// deserialization into a BTreeMap could silently replace an earlier value.
fn encoding_axis<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<BTreeMap<String, usize>>>, D::Error> {
    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Bins(#[serde(deserialize_with = "config::column_counts")] BTreeMap<String, usize>);
    let maps = Option::<Vec<Bins>>::deserialize(deserializer)?;
    Ok(maps.map(|v| v.into_iter().map(|Bins(bins)| bins).collect()))
}

#[derive(Debug, Serialize)]
pub struct SeedResult {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roc_auc: Option<f64>,
    pub seed: u64,
    /// One-based selected epoch, including the absolute margin rule.
    pub best_epoch: u32,
    /// Total passes, including any spent waiting for another improvement.
    pub completed_epochs: u32,
    pub score: f64,
    /// Validation metrics at the selected epoch. Log fits use unscaled log
    /// units; known-offset fits use final readings.
    pub metrics: crate::metrics::Metrics,
    /// Time in the invocation that finished this fit, excluding input preflight.
    /// Reusing a fit preserves its original measurement.
    pub elapsed_seconds: f64,
    /// Set for a previously finished fit or a restored training checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery: Option<FitRecovery>,
    pub model: PathBuf,
}

/// Averages use the validation epoch selected by each independent fit.
#[derive(Debug, Serialize)]
pub struct Trial {
    /// One-based position in the full grid, even when the search is sampled.
    pub number: usize,
    pub model: Model,
    /// Omitted numeric and categorical columns, in lexical order.
    pub drop_features: Vec<String>,
    /// Explicit numeric encoding, if varied. An empty map selects scalars.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub piecewise_bins: Option<BTreeMap<String, usize>>,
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
    /// Present only for a sampled search. Numbers refer to the full grid.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingSummary>,
    /// Smaller is better, including `1 - ndcg_at_10` for ranking.
    pub metric: &'static str,
    pub selected_config: PathBuf,
    /// First predeclared seed of the winning trial, never the best seed.
    pub selected_model: PathBuf,
    /// Best mean first. Ties keep grid order.
    pub leaderboard: Vec<Trial>,
    /// Peak RAM of the process finishing the search, excluding earlier processes.
    #[serde(flatten)]
    pub memory: crate::ProcessMemory,
}

// Always project from the base schema, including when restoring the winner.
// A trial cannot add a label, group ID or any other undeclared column.
fn trial_schema(
    base: &Schema,
    sorted: &[String],
    bins: Option<&BTreeMap<String, usize>>,
    scaling: Option<TargetScaling>,
) -> Result<Schema> {
    let mut schema = base.clone();
    let keep = |name: &String| sorted.binary_search(name).is_err();
    schema.features.retain(keep);
    if let Some(bins) = bins {
        schema.piecewise_bins.clone_from(bins);
    } else {
        schema.piecewise_bins.retain(|name, _| keep(name));
    }
    if let Some(scaling) = scaling {
        schema.target_scaling = scaling;
    }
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

impl Grid {
    /// Read a YAML or TOML grid, including an [`@data/`](config::dataset_path)
    /// path. The base recipe supplies both CSV paths.
    ///
    /// ```no_run
    /// use tabrivet::{Config, Grid};
    /// let base = Config::load("examples/cars/classifier.yaml".as_ref())?;
    /// let grid = Grid::load("examples/cars/members.yaml".as_ref())?;
    /// let plan = grid.plan(&base)?;
    /// assert_eq!(plan.seeds, [42, 7, 123]);
    /// assert_eq!(plan.fits, 6); // One fit per setting and seed.
    /// let report = grid.run(&base, "runs/car-members".as_ref(), None)?;
    /// assert_eq!(report.selected_model, report.leaderboard[0].runs[0].model);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn load(path: &Path) -> Result<Self> {
        config::read_settings(&config::dataset_path(path)?)
    }

    /// Run one fit at a time within the recipe's thread budget. Interrupts
    /// preserve the active checkpoint and prevent selection on partial results.
    pub fn run(
        &self,
        base: &Config,
        path: &Path,
        interrupt: Option<&AtomicBool>,
    ) -> Result<TuningReport> {
        let opts = TuningOptions {
            interrupt,
            ..Default::default()
        };
        match self.run_with(base, path, opts)? {
            TuningOutcome::Complete(report) => Ok(*report),
            TuningOutcome::Paused(_) => {
                anyhow::bail!("tuning interrupted; resume with tune --resume")
            }
        }
    }

    /// Run a search in one or more sessions. `max_fits` counts only fits
    /// finished in this invocation. Only a complete search selects a winner.
    /// `@run/name` uses the existing absolute `TABRIVET_RUN_ROOT` directory.
    ///
    /// ```no_run
    /// use tabrivet::{Config, Grid, TuningOptions, TuningOutcome};
    /// let config = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
    /// let grid = Grid::load("examples/restaurants/search.yaml".as_ref())?;
    /// let path = std::path::Path::new("runs/restaurant-search");
    /// let first = TuningOptions { max_fits: Some(6), ..Default::default() };
    /// if let TuningOutcome::Paused(p) = grid.run_with(&config, path, first)? {
    ///     assert_eq!((p.completed_fits, p.next_trial, p.next_seed), (6, 6, 42));
    ///     let rest = TuningOptions { resume: true, ..Default::default() };
    ///     grid.run_with(&config, path, rest)?;
    /// }
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn run_with(
        &self,
        base: &Config,
        path: &Path,
        options: TuningOptions<'_>,
    ) -> Result<TuningOutcome> {
        storage::run::within(path, storage::run::Kind::Tune, |path| {
            self.execute(base, path, options, None)
        })
    }

    /// Grow a **completed** sampled search into a new, independent directory.
    /// The only grid change allowed is a larger `sample.trials`. Every original
    /// fit is verified and copied before training the added trials. The new
    /// directory needs only the fitted inference bundles, not the old optimizer
    /// checkpoints or logs. The original directory is read-only.
    ///
    /// `max_fits` counts new fits only. After a pause call [`Self::run_with`]
    /// with `resume: true` on the new directory and the larger grid.
    ///
    /// ```no_run
    /// use tabrivet::{Config, Grid, TuningOptions, TuningOutcome};
    /// let base = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
    /// let grid = Grid::load("examples/restaurants/search.yaml".as_ref())?;
    /// let four = std::path::Path::new("runs/four");
    /// grid.run(&base, four, None)?;
    /// let six = grid.with_trials(6)?;
    /// let out = six.extend_from(&base, four, "runs/six".as_ref(), TuningOptions::default())?;
    /// if let TuningOutcome::Complete(report) = out {
    ///     assert_eq!(report.leaderboard.len(), 6);
    /// }
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn extend_from(
        &self,
        base: &Config,
        source: &Path,
        path: &Path,
        options: TuningOptions<'_>,
    ) -> Result<TuningOutcome> {
        ensure!(!options.resume, "use resume or extend_from, not both");
        storage::run::within(path, storage::run::Kind::Tune, |path| {
            self.execute(base, path, options, Some(source))
        })
    }

    fn execute(
        &self,
        base: &Config,
        path: &Path,
        options: TuningOptions<'_>,
        source: Option<&Path>,
    ) -> Result<TuningOutcome> {
        let mut plan = self.plan(base)?;
        let sampling = plan.sampling();
        let mut config = base.clone();
        config.data.train = config.data.train.canonicalize()?;
        config.data.validation = config.data.validation.canonicalize()?;
        let mut search = recovery::Search::open(path, &config, self, &mut plan, options, source)?;
        let seeds = &plan.seeds;
        let mut inputs: Option<Inputs> = None;
        let mut leaderboard = Vec::with_capacity(plan.trials.len());
        for trial in plan.trials {
            let PlannedTrial {
                number,
                model,
                training,
                target_scaling,
                piecewise_bins,
                drop_features,
            } = trial;
            config.model = model;
            config.schema = trial_schema(
                &base.schema,
                &drop_features,
                piecewise_bins.as_ref(),
                target_scaling,
            )?;
            config.training.clone_from(&training);
            let mut runs = Vec::with_capacity(seeds.len());
            let mut huber = None;
            let mut buffers = None;
            for &seed in seeds {
                config.training.seed = seed;
                let Some(fit) = search
                    .fit(&config, number, inputs.as_ref())
                    .with_context(|| format!("trial {number}, seed {seed}"))?
                else {
                    return Ok(TuningOutcome::Paused(search.pause(number, seed)));
                };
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
                runs.push(fit.result);
            }
            let mean_score = runs.iter().map(|r| r.score).sum::<f64>() / seeds.len() as f64;
            let variance = runs
                .iter()
                .map(|r| (r.score - mean_score).powi(2))
                .sum::<f64>()
                / seeds.len() as f64;
            leaderboard.push(Trial {
                number,
                model,
                drop_features,
                piecewise_bins,
                target_scaling,
                huber,
                training,
                buffers: buffers.context("missing training input budgets")?,
                runs,
                mean_score,
                stddev: variance.sqrt(),
            });
            search.finish_import(&leaderboard, base)?;
        }
        leaderboard.sort_by(trial_order);
        let winner = &leaderboard[0];
        winner.select(&mut config, &base.schema)?;
        let report = TuningReport {
            inputs: inputs.context("empty tuning grid")?,
            sampling,
            metric: plan.metric,
            selected_config: path.join("selected.yaml"),
            selected_model: winner.runs[0].model.clone(),
            leaderboard,
            memory: crate::ProcessMemory::capture(),
        };
        // A process may have exited between the two atomic publications.
        if options.resume && report.selected_config.try_exists()? {
            ensure!(
                !report.selected_config.is_symlink()
                    && Config::load(&report.selected_config)? == config,
                "existing selected.yaml differs from the winning tuning recipe"
            );
        } else {
            config.write_new(&report.selected_config)?;
        }
        storage::atomic(&path.join("report.json"), false, |file| {
            Ok(serde_json::to_writer_pretty(file, &report)?)
        })?;
        Ok(TuningOutcome::Complete(Box::new(report)))
    }
}

impl Trial {
    fn select(&self, config: &mut Config, schema: &Schema) -> Result<()> {
        config.model = self.model;
        config.schema = trial_schema(
            schema,
            &self.drop_features,
            self.piecewise_bins.as_ref(),
            self.target_scaling,
        )?;
        config.training.clone_from(&self.training);
        Ok(())
    }
}

// Imports can execute before an earlier-numbered trial with the same score.
fn trial_order(a: &Trial, b: &Trial) -> std::cmp::Ordering {
    a.mean_score
        .total_cmp(&b.mean_score)
        .then(a.number.cmp(&b.number))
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
    use crate::Task;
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
    let trials = grid.plan(&base)?.trials;
    assert!(trials.iter().all(|t| t.training.huber_cutoff.is_none()));
    assert_eq!(trials[0].training.huber_delta, None);
    assert_eq!(trials[1].training.huber_delta, Some(0.25));
    grid.huber_cutoff = Some(vec![Some(1.)]);
    assert!(grid.plan(&base).is_err());
    grid.huber_delta = None;
    grid.huber_cutoff = Some(vec![Some(1.), Some(1.)]);
    assert!(grid.plan(&base).is_err());
    base.training.huber_cutoff = None;
    base.schema.task = Task::Binary;
    grid.huber_cutoff = Some(vec![None]);
    grid.seeds = Some(vec![42, 7]);
    assert!(grid.plan(&base).is_err());
    Ok(())
}
