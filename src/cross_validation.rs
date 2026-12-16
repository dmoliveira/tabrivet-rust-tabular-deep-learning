//! Grouped outer evaluation of one fixed training recipe.
//!
//! Only `data.train` is partitioned. `data.validation` must contain
//! different groups and selects the checkpoint **inside** every fit.
//! Every source row is scored by a model that never saw its group.
//! For planning or writing a single split, use [`CsvFolds`] directly.

mod export;
pub use export::FoldPredictions;

use crate::{
    Backend, Config, Metrics, Predictor, ProcessMemory, WeightedReport,
    data::{CsvFolds, Dataset},
    metrics::folds::{Scores, Weights, equal_fold},
    storage, train,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

/// Options for [`cross_validate`]. Defaults to five folds and split seed
/// 42. The model seed is always the recipe's `training.seed`.
#[derive(Clone, Copy, Debug)]
pub struct FoldOptions<'a> {
    /// Exact ID column present in both files. Ranking infers the query ID.
    pub group: Option<&'a str>,
    /// Number of fresh fits (2–1,024), at most the number of source IDs.
    pub folds: usize,
    /// Break ties between equal-sized groups.
    pub split_seed: u64,
    /// Optionally score the same held-out predictions with row weights too.
    /// Does not change fitting or checkpoint selection. Unsupported for ranking.
    pub weight_column: Option<&'a str>,
}

impl Default for FoldOptions<'_> {
    fn default() -> Self {
        Self {
            group: None,
            folds: 5,
            split_seed: 42,
            weight_column: None,
        }
    }
}

/// Additional results requested from [`FoldOptions::run_with`].
/// The default is the same as [`FoldOptions::run`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FoldOutputs {
    /// Also weight each source group equally. See [`FoldOptions::run_equal_groups`].
    pub equal_groups: bool,
    /// Save one prediction per source row in `out-of-fold.csv`.
    pub out_of_fold: bool,
}

/// One fit and its independent evaluation. `train` and `outer` include
/// group counts even for non-ranking tasks.
#[derive(Debug, Serialize)]
pub struct FoldResult {
    /// Zero-based fold number.
    pub fold: usize,
    pub train: Dataset,
    pub outer: Dataset,
    pub completed_epochs: u32,
    pub best_epoch: u32,
    /// Metrics on the fixed checkpoint-selection CSV at `best_epoch`.
    pub selection: Metrics,
    /// Metrics on this fold's held-out groups only.
    pub metrics: Metrics,
    /// Same outer predictions, with explicit or inverse-size evaluation weights.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weighted: Option<WeightedReport>,
    pub model: PathBuf,
    /// Verified model identity, including the fold's fitted preprocessing.
    pub content_sha256: String,
}

/// The optional second evaluation. Pooled weights use one denominator
/// across all rows. Each fold must have positive total weight.
#[derive(Debug, Serialize)]
pub struct WeightedFolds {
    /// Numeric weight column, or the ID column if `inverse_group_size` is true.
    pub column: String,
    /// Each row received `1 / source rows with this ID`. Omitted from
    /// serialized reports when a numeric weight column was used.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub inverse_group_size: bool,
    pub pooled: WeightedReport,
    pub equal_fold: Metrics,
}

/// Complete out-of-fold results. Counts in both summaries are totals;
/// equal-fold R² is absent if any fold has a constant target.
#[derive(Debug, Serialize)]
pub struct FoldReport {
    pub group: String,
    pub split_seed: u64,
    pub training_seed: u64,
    /// Original input before splitting.
    pub source: Dataset,
    /// Disjoint validation set shared by all fits.
    pub selection: Dataset,
    pub folds: Vec<FoldResult>,
    /// One reduction over all held-out rows (eligible queries for ranking).
    pub pooled: Metrics,
    /// Arithmetic mean of each of the finalized fold metrics.
    pub equal_fold: Metrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weighted: Option<WeightedFolds>,
    /// Present only if [`FoldOutputs::out_of_fold`] was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_of_fold: Option<FoldPredictions>,
    /// From planning through scoring and optional export, before writing the report.
    pub elapsed_seconds: f64,
    /// Process-wide high-water mark through scoring, not a sum of fit peaks.
    #[serde(flatten)]
    pub memory: ProcessMemory,
}

/// Train on each group complement in order and score its held-out groups.
/// Fits are sequential. A fresh `run` directory retains the selection
/// snapshot, one pair of CSVs per fold, checkpoints and `report.json`.
/// Budget about `folds` times the source CSV size on disk for the splits.
/// The report is published only after all folds succeed. It selects no
/// winning fold and does not fit a final model.
///
/// ```no_run
/// use tabrivet::{Config, FoldOptions, cross_validate};
/// let recipe = Config::load("examples/motion/classifier.yaml".as_ref())?;
/// let options = FoldOptions { group: Some("subject"), ..Default::default() };
/// let report = cross_validate(&recipe, &options, "runs/new-people")?;
/// assert_eq!(report.pooled.rows(), 5962);
/// println!("{:?} vs {:?}", report.pooled, report.equal_fold);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn cross_validate(
    config: &Config,
    options: &FoldOptions<'_>,
    run: impl AsRef<Path>,
) -> Result<FoldReport> {
    options.run(config, run.as_ref(), None)
}

impl FoldOptions<'_> {
    /// Like [`cross_validate`], with an optional cancellation flag.
    /// An interrupted fit may leave a checkpoint, never a partial summary.
    pub fn run(
        &self,
        config: &Config,
        run: &Path,
        interrupt: Option<&AtomicBool>,
    ) -> Result<FoldReport> {
        self.run_with(config, run, FoldOutputs::default(), interrupt)
    }

    /// Like [`Self::run`], also scoring the held-out predictions with
    /// one unit of total weight per source group. No weight CSV is needed.
    /// The fold plan supplies `1 / group size` for every row. This affects
    /// neither fitting nor checkpoint selection.
    ///
    /// `weighted.pooled` combines weighted counts and errors before
    /// finalizing. For example, it takes one square root for RMSE, not
    /// the mean of the separate group RMSEs. `weighted.equal_fold`
    /// averages the resulting within-fold metrics.
    ///
    /// Requires `weight_column: None` and at most 1,000,000 rows in
    /// any group (minimum weight `1e-6`). Ranking already counts queries.
    ///
    /// ```
    /// use tabrivet::{Config, FoldOptions};
    /// let recipe = Config::load("examples/stops/wait.yaml".as_ref())?;
    /// let opts = FoldOptions { group: Some("stop"), folds: 2, ..Default::default() };
    /// let tmp = tempfile::tempdir()?;
    /// let report = opts.run_equal_groups(&recipe, &tmp.path().join("bus"), None)?;
    /// let weights = report.weighted.unwrap();
    /// assert_eq!(weights.pooled.weight_sum, 2.); // 8 trips at Market, 1 at Hill
    /// assert!(weights.inverse_group_size);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn run_equal_groups(
        &self,
        config: &Config,
        run: &Path,
        interrupt: Option<&AtomicBool>,
    ) -> Result<FoldReport> {
        self.run_with(
            config,
            run,
            FoldOutputs {
                equal_groups: true,
                ..Default::default()
            },
            interrupt,
        )
    }

    /// Choose optional outputs without fitting or predicting a second time.
    ///
    /// `out-of-fold.csv` is in the original training CSV order, even for
    /// interleaved groups. It contains `source_row` (one-based data record),
    /// `fold` (zero-based index into [`FoldReport::folds`]) and the ordinary
    /// [`Predictor::predict_csv`] fields. It omits targets, IDs and weights.
    /// Pair it with the exact source via [`crate::PredictionCsv::scores`] or
    /// [`crate::RankingCsv::scores`]. Check both SHA-256 values before using
    /// scores from separate files.
    ///
    /// Export uses one temporary file under `run` (four bytes per raw
    /// output per row), then scans the source IDs once with at most 8 KiB
    /// of prediction data per fold. It publishes a complete CSV before
    /// `report.json`. Use the report as the run's completion marker.
    ///
    /// ```
    /// use tabrivet::{Config, FoldOptions, FoldOutputs, PredictionColumns, PredictionCsv};
    /// let config = Config::load("examples/stops/wait.yaml".as_ref())?;
    /// let opts = FoldOptions { group: Some("stop"), folds: 2, ..Default::default() };
    /// let outputs = FoldOutputs { equal_groups: true, out_of_fold: true };
    /// let temp = tempfile::tempdir()?;
    /// let report = opts.run_with(&config, &temp.path().join("run"), outputs, None)?;
    /// let file = report.out_of_fold.unwrap();
    /// let mut csv = PredictionCsv::new("minutes", PredictionColumns::Regression("prediction"));
    /// csv.scores = Some(&file.path);
    /// let scores = csv.report(&config.data.train)?;
    /// assert_eq!(scores.input_sha256, report.source.sha256);
    /// assert_eq!(scores.scores_sha256, Some(file.sha256));
    /// assert_eq!(scores.report.metrics.rows(), 9);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn run_with(
        &self,
        config: &Config,
        run: &Path,
        outputs: FoldOutputs,
        interrupt: Option<&AtomicBool>,
    ) -> Result<FoldReport> {
        let FoldOutputs {
            equal_groups,
            out_of_fold,
        } = outputs;
        let start = Instant::now();
        let check = || check_interrupt(interrupt);
        check()?;
        ensure!(
            config.model.shared_members == 1,
            "cross-validation currently requires a single network per fold"
        );
        if equal_groups {
            ensure!(
                self.weight_column.is_none(),
                "equal groups cannot be combined with weight_column"
            );
            ensure!(
                config.schema.task != crate::Task::Ranking,
                "ranking already gives each eligible query one vote"
            );
        }
        ensure!(
            !run.try_exists()?,
            "choose a new cross-validation directory: {}",
            run.display()
        );
        let plan = self.plan(config, check)?;
        let weights = if equal_groups {
            ensure!(
                plan.plan().largest_group() <= 1_000_000,
                "equal groups require at most 1000000 rows per group (minimum weight 1e-6)"
            );
            Some(Weights::EqualGroups(&plan))
        } else {
            self.weight_column.map(Weights::Column)
        };
        let (recipe, selection) = snapshot(config, run, &plan, check)?;
        let mut fits = Fits {
            plan: &plan,
            selection: &selection,
            run,
            recipe,
            interrupt,
            weights,
            export: out_of_fold
                .then(|| export::Spool::new(run, &config.schema))
                .transpose()?,
        };
        let mut scores = Scores::new(&config.schema, weights.is_some())?;
        let mut folds = Vec::with_capacity(self.folds);
        for fold in 0..self.folds {
            check()?;
            folds.push(fits.fit(fold, &mut scores)?);
        }
        check()?;
        let (pooled, weighted) = scores.finish()?;
        let summary = plan.summary();
        ensure!(
            pooled.rows() == summary.input.rows,
            "incomplete outer coverage"
        );
        let equal = equal_fold(&pooled, folds.iter().map(|f| &f.metrics));
        let weighted = weighted.zip(weights).map(|(pooled, source)| {
            let equal_fold = equal_fold(
                &pooled.metrics,
                folds
                    .iter()
                    .map(|f| &f.weighted.as_ref().expect("same scoring options").metrics),
            );
            WeightedFolds {
                column: source.column().into(),
                inverse_group_size: equal_groups,
                pooled,
                equal_fold,
            }
        });
        let out_of_fold = fits
            .export
            .map(|spool| spool.publish(run, &plan, &config.schema, check))
            .transpose()?;
        let report = FoldReport {
            group: summary.group.into(),
            split_seed: self.split_seed,
            training_seed: config.training.seed,
            source: summary.input.clone(),
            selection,
            folds,
            pooled,
            equal_fold: equal,
            weighted,
            out_of_fold,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            memory: ProcessMemory::capture(),
        };
        storage::atomic(&run.join("report.json"), false, |file| {
            serde_json::to_writer_pretty(file, &report)?;
            check()
        })?;
        Ok(report)
    }

    fn plan(&self, config: &Config, check: impl Fn() -> Result<()>) -> Result<CsvFolds> {
        if let Some(column) = self.weight_column {
            config.schema.validate_weight_column(column)?;
        }
        let mut previous = String::new();
        let plan = CsvFolds::from_config_with(
            config,
            self.group,
            self.folds,
            self.split_seed,
            |row, id| {
                if row.is_multiple_of(65536) {
                    check()?;
                }
                // Filtering a two-fold input could hide a reversed boundary.
                if config.schema.group.is_some() && id != previous {
                    ensure!(
                        id > previous.as_str(),
                        "data row {row}: query IDs must be sorted"
                    );
                    id.clone_into(&mut previous);
                }
                Ok(())
            },
        )?;
        let summary = plan.summary();
        ensure!(
            Some(summary.group) != self.weight_column
                && Some(summary.group) != config.training.weight_column.as_deref(),
            "group must be separate from weight columns"
        );
        check()?;
        if let Some(name) = self.weight_column {
            plan.check_weights(name, check)?;
        }
        Ok(plan)
    }
}

fn check_interrupt(interrupt: Option<&AtomicBool>) -> Result<()> {
    ensure!(
        !interrupt.is_some_and(|x| x.load(Ordering::Relaxed)),
        "cross-validation interrupted"
    );
    Ok(())
}

fn snapshot(
    config: &Config,
    run: &Path,
    plan: &CsvFolds,
    check: impl Fn() -> Result<()>,
) -> Result<(Config, Dataset)> {
    // Validate the exact snapshot that will be used in every epoch,
    // including when the caller's validation path is replaced later.
    let parent = run
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut snapshot = tempfile::NamedTempFile::new_in(parent)?;
    let mut input = File::open(&config.data.validation).context("opening selection CSV")?;
    ensure!(
        input.metadata()?.is_file(),
        "expected a regular selection CSV"
    );
    std::io::copy(&mut input, &mut snapshot)?;
    snapshot.as_file().sync_all()?;
    let selection = plan
        .selection(snapshot.path(), &check)
        .context("checking selection IDs")?;
    check()?;
    fs::create_dir(run)?;
    let mut recipe = config.clone();
    recipe.data.validation = run.join("selection.csv");
    snapshot.persist_noclobber(&recipe.data.validation)?;
    Ok((recipe, selection))
}

struct Fits<'a> {
    plan: &'a CsvFolds,
    selection: &'a Dataset,
    recipe: Config,
    run: &'a Path,
    interrupt: Option<&'a AtomicBool>,
    weights: Option<Weights<'a>>,
    export: Option<export::Spool>,
}

impl Fits<'_> {
    fn fit(&mut self, fold: usize, scores: &mut Scores) -> Result<FoldResult> {
        let summary = self.plan.summary();
        let size = summary.folds[fold];
        let source_groups = summary.input.groups.context("missing source group count")?;
        let check = || check_interrupt(self.interrupt);
        let dir = self.run.join(format!("fold-{fold:03}"));
        let [train_hash, outer_hash] = self.plan.write_outer(fold, &dir, check)?;
        self.recipe.data.train = dir.join("train.csv");
        let fit = train::train(
            &self.recipe,
            &dir.join("fit"),
            None,
            train::Options {
                interrupt: self.interrupt,
                ..Default::default()
            },
        )
        .with_context(|| format!("training fold {fold}"))?;
        ensure!(
            fit.status != train::Status::Paused,
            "cross-validation interrupted at fold {fold}"
        );
        fit.inputs.verify(&self.recipe, |_| check())?;
        let mut train = fit.inputs.train;
        ensure!(
            train.rows == summary.input.rows - size.rows
                && train.sha256 == train_hash
                && fit.inputs.validation.rows == self.selection.rows
                && fit.inputs.validation.sha256 == self.selection.sha256,
            "fold {fold} training or selection inputs changed"
        );
        train.groups = Some(source_groups - size.groups as u64);
        let best = fit.best.context("missing best validation epoch")?;
        let model = fit.best_model.context("missing best model")?;
        let predictor = Predictor::load(&model, Backend::Cpu)?;
        let (mut outer, metrics, weighted) = scores
            .holdout(
                &predictor,
                &dir.join("outer.csv"),
                self.recipe.training.batch_size,
                self.weights,
                check,
                |logits| match &mut self.export {
                    Some(export) => export.append(logits),
                    None => Ok(()),
                },
            )
            .with_context(|| format!("scoring fold {fold}"))?;
        ensure!(
            outer.rows == size.rows && metrics.rows() == outer.rows && outer.sha256 == outer_hash,
            "fold {fold} outer input changed"
        );
        outer.groups = Some(size.groups as u64);
        if let Some(export) = &mut self.export {
            export.seal(outer.rows, predictor.profile().target)?;
        }
        Ok(FoldResult {
            fold,
            train,
            outer,
            completed_epochs: fit.completed_epochs,
            best_epoch: best.epoch,
            selection: best.metrics,
            metrics,
            weighted,
            model,
            content_sha256: predictor.content_sha256().to_owned(),
        })
    }
}
