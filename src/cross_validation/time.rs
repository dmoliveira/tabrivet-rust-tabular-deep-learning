//! Sequential fits on one immutable timeline. No external validation data.
use super::{
    Evaluation, FoldPredictions, FoldResult, Partition, WeightedFolds, check_interrupt, export,
    parent_dir, preflight, publish,
};
use crate::{
    Metrics, ProcessMemory,
    data::{CsvTimeFolds, Dataset, TimeAxis, TimeSplit, TimeWindow},
    metrics::folds::Weights,
};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{fs, path::Path, sync::atomic::AtomicBool, time::Instant};

/// Controls for [`CsvTimeFolds::backtest_with`]. These affect neither
/// training nor checkpoint selection.
#[derive(Debug, Default, Clone, Copy)]
pub struct BacktestOptions<'a> {
    /// Also score with this numeric column. Each test window needs at
    /// least one positive weight. Other rows need no evaluation weights.
    pub weight_column: Option<&'a str>,
    /// Stream test predictions to `out-of-fold.csv` in source order.
    pub out_of_fold: bool,
    /// Set to request cancellation. Completed fits may remain on disk.
    pub interrupt: Option<&'a AtomicBool>,
}

/// One chronological fit. The fields of `result` appear directly in
/// the fold's JSON object, as in a grouped [`super::FoldReport`].
#[derive(Debug, Serialize)]
pub struct BacktestFold {
    /// Zero-based, half-open positions in the original training source.
    pub window: TimeWindow,
    /// Identity of this fold's earlier checkpoint-selection file.
    pub validation: Dataset,
    /// `selection` scores validation; `outer` and `metrics` refer to test.
    #[serde(flatten)]
    pub result: FoldResult,
}

/// Evaluation on the disjoint test windows, oldest first. The initial
/// history does not contribute to either summary.
#[derive(Debug, Serialize)]
pub struct BacktestReport {
    /// `groups` counts distinct target times when lengths are measured
    /// in timestamps. Window endpoints and metrics always use physical rows.
    pub source: Dataset,
    pub axis: TimeAxis,
    pub options: TimeSplit,
    pub training_seed: u64,
    pub folds: Vec<BacktestFold>,
    /// Combine all test rows before computing the metrics.
    pub pooled: Metrics,
    /// Average the finalized metrics. Counts remain totals. R² is absent
    /// if any test window has a constant target.
    pub equal_fold: Metrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weighted: Option<WeightedFolds>,
    /// One prediction per test record, excluding the initial history.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_of_fold: Option<FoldPredictions>,
    /// Temporary CSV bytes, including the header and any interior gaps.
    /// This file is released before publishing the report.
    pub snapshot_bytes: u64,
    /// From snapshot preparation through scoring and optional CSV export.
    /// Excludes constructing the plan and publishing the report.
    pub elapsed_seconds: f64,
    /// Process-wide high-water mark, including any earlier work.
    #[serde(flatten)]
    pub memory: ProcessMemory,
}

impl CsvTimeFolds {
    /// Train a fresh network on each expanding or rolling history, choose
    /// a checkpoint on the following selection window and score it on the
    /// next test window. Use [`Self::from_recipe`] or [`Self::from_config`]
    /// and a single network per fit. The original `data.validation` is never
    /// used for selection.
    ///
    /// A new directory retains `fold-000/train.csv`, `validation.csv`,
    /// `test.csv`, `fit/` and so on. Budget disk for all these files plus
    /// one temporary CSV from the start of the first training window.
    /// `report.json` marks a complete run. No winning fold or final refit.
    ///
    /// ```no_run
    /// use tabrivet::data::{CsvTimeFolds, TimeAxis, TimeSplit};
    /// let axis = TimeAxis::new("target_time").with_origin("origin_time");
    /// let split = TimeSplit {
    ///     test_rows: Some(1008), selection_rows: 1008, gap: 5,
    ///     ..Default::default()
    /// };
    /// let plan = CsvTimeFolds::from_recipe("examples/energy/forecast.yaml", axis, split)?;
    /// let report = plan.backtest("runs/five-weeks")?;
    /// assert_eq!(report.pooled.rows(), 5040);
    /// println!("Week one: {:?}", report.folds[0].result.metrics);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn backtest(&self, run: impl AsRef<Path>) -> Result<BacktestReport> {
        self.backtest_with(run, BacktestOptions::default())
    }

    /// Like [`Self::backtest`], with optional weighted metrics, cancellation
    /// and export in the same scoring pass. `out-of-fold.csv` starts with
    /// `source_row` (one-based data record in the original file) and `fold`
    /// (zero-based), then the usual [`crate::Predictor::predict_csv`] fields.
    /// Join by `source_row`, **not** by zipping with the full training CSV.
    pub fn backtest_with(
        &self,
        run: impl AsRef<Path>,
        options: BacktestOptions<'_>,
    ) -> Result<BacktestReport> {
        let start = Instant::now();
        let run = run.as_ref();
        let config = self.recipe()?;
        let plan = self.summary();
        let check = || check_interrupt(options.interrupt);
        preflight(config, run, options.interrupt)?;
        let mut snapshot = self.snapshot(parent_dir(run)?, options.weight_column, check)?;
        let snapshot_bytes = snapshot.bytes()?;
        let rows = plan.input.rows - plan.windows[0].test.start;
        fs::create_dir(run)?;
        let mut fit_all = |mut csv: Option<&mut export::Output<'_>>| -> Result<_> {
            let weights = options.weight_column.map(Weights::Column);
            let mut evaluation = Evaluation::new(config, weights, options.interrupt)?;
            let mut recipe = config.clone();
            let mut folds = Vec::with_capacity(plan.windows.len());
            for (fold, window) in plan.windows.iter().enumerate() {
                check()?;
                let dir = run.join(format!("fold-{fold:03}"));
                let [train, validation, outer] = snapshot.write(fold, &dir, check)?;
                recipe.data.train = dir.join("train.csv");
                recipe.data.validation = dir.join("validation.csv");
                let split = Partition {
                    fold,
                    train,
                    selection: &validation,
                    outer,
                    outer_file: "test.csv",
                };
                let mut row = window.test.start;
                let (result, _) =
                    evaluation.fit(&recipe, &dir, split, |target, logits, offsets| {
                        if let Some(out) = csv.as_mut() {
                            for (i, values) in
                                logits.chunks_exact(config.schema.outputs()).enumerate()
                            {
                                row += 1;
                                out.push(
                                    row,
                                    fold,
                                    target,
                                    values,
                                    offsets.get(i).map(|o| o.initial),
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                ensure!(
                    csv.is_none() || row == window.test.end,
                    "incorrect test prediction count"
                );
                folds.push(BacktestFold {
                    window: window.clone(),
                    validation,
                    result,
                });
            }
            let summary = evaluation.finish(rows, folds.iter().map(|f| &f.result))?;
            Ok((folds, summary))
        };
        let (results, out_of_fold) = if options.out_of_fold {
            let (results, file) =
                export::publish(run, &config.schema, rows, check, |out| fit_all(Some(out)))?;
            (results, Some(file))
        } else {
            (fit_all(None)?, None)
        };
        drop(snapshot);
        let (folds, (pooled, equal_fold, weighted)) = results;
        let report = BacktestReport {
            source: plan.input.clone(),
            axis: plan.axis.clone(),
            options: plan.options,
            training_seed: config.training.seed,
            folds,
            pooled,
            equal_fold,
            weighted,
            out_of_fold,
            snapshot_bytes,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            memory: ProcessMemory::capture(),
        };
        publish(run, report, options.interrupt)
    }
}
