use anyhow::{Context, Result};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::data::{CsvTimeFolds, LabelAudit, TimeAxis, TimeOrder, TimeSplit, TimeUnit};

#[derive(clap::Args)]
pub(super) struct AuditLabels {
    /// UTF-8 CSV with a header, in any row order.
    #[arg(value_parser = crate::input_path())]
    input: PathBuf,
    /// Prediction time column. Equal origins stay in the same window.
    #[arg(long, value_name = "COLUMN")]
    origin: String,
    /// Label arrival time column. An arrival at a cutoff is excluded.
    #[arg(long, value_name = "COLUMN")]
    available: String,
    /// Binary 0/1 column. Leave both target and arrival empty for unknown outcomes.
    #[arg(long, value_name = "COLUMN")]
    target: String,
    /// First validation origin (inclusive). Earlier origins belong to fit.
    #[arg(long, value_name = "TIME", allow_negative_numbers = true)]
    validation_start: String,
    /// First test origin (inclusive). Test includes every observed outcome.
    #[arg(long, value_name = "TIME", allow_negative_numbers = true)]
    test_start: String,
    /// Fixed-width byte order or signed integer order for both columns and cutoffs.
    #[arg(long, value_enum, default_value = "text")]
    time_order: TimeOrder,
}

impl AuditLabels {
    pub(super) fn run(self) -> Result<()> {
        let start = Instant::now();
        let mut audit = LabelAudit::new(self.origin, self.available, self.target);
        audit.order = self.time_order;
        let report = audit.report(&self.input, &self.validation_start, &self.test_start)?;
        super::print_measured(report, start)
    }
}

#[derive(clap::Args)]
pub(super) struct Args {
    /// YAML or TOML recipe. Split data.train only. No validation file needed.
    #[arg(
        required_unless_present = "input",
        conflicts_with = "input",
        requires = "selection_rows"
    )]
    config: Option<PathBuf>,
    /// Alternatively, split a raw CSV without a training recipe.
    #[arg(long, value_parser = crate::input_path())]
    input: Option<PathBuf>,
    #[command(flatten)]
    windows: Windows,
    /// Earlier units reserved for checkpoint selection, separate from test.
    #[arg(long)]
    selection_rows: Option<u64>,
    /// Zero-based evaluation window. Omit to preview all ranges.
    #[arg(long, requires = "output")]
    holdout: Option<usize>,
    /// New directory for train.csv, test.csv and optional validation.csv and config.yaml.
    #[arg(short, long, requires = "holdout")]
    output: Option<PathBuf>,
}

#[derive(clap::Args)]
struct Windows {
    /// Column of increasing label times. Ties require --unit timestamps.
    #[arg(long)]
    time: String,
    /// Count every length (including gaps and *-rows) in rows or distinct target times.
    #[arg(long, value_enum, default_value = "rows")]
    unit: TimeUnit,
    /// Check that earlier labels are available at the next window's first forecast.
    #[arg(long)]
    origin: Option<String>,
    /// Fixed-width byte order or signed integer order for both clock columns.
    #[arg(long, value_enum, default_value = "text")]
    time_order: TimeOrder,
    /// Number of adjacent evaluation windows (2–1024).
    #[arg(long, default_value_t = 5)]
    folds: usize,
    /// Evaluation units per fold. Defaults to floor(units / (folds + 1)).
    #[arg(long)]
    test_rows: Option<u64>,
    /// Units omitted before test and, when present, before selection.
    #[arg(long, default_value_t = 0)]
    gap: u64,
    /// Keep this many training units at most. By default use all earlier history.
    #[arg(long)]
    max_train_rows: Option<u64>,
}

impl Windows {
    fn settings(self, selection_rows: u64) -> (TimeAxis, TimeSplit, TimeUnit) {
        let axis = TimeAxis {
            time: self.time,
            origin: self.origin,
            order: self.time_order,
        };
        let options = TimeSplit {
            folds: self.folds,
            test_rows: self.test_rows,
            selection_rows,
            max_train_rows: self.max_train_rows,
            gap: self.gap,
        };
        (axis, options, self.unit)
    }
}

impl Args {
    pub(super) fn run(self) -> Result<()> {
        let start = Instant::now();
        let (axis, options, unit) = self.windows.settings(self.selection_rows.unwrap_or(0));
        let plan = if let Some(path) = self.config {
            CsvTimeFolds::from_recipe_with_unit(path, axis, options, unit)?
        } else {
            CsvTimeFolds::from_csv_with_unit(
                &self.input.context("missing --input")?,
                axis,
                options,
                unit,
            )?
        };
        let mut report = serde_json::to_value(plan.summary())?;
        if let (Some(id), Some(dir)) = (self.holdout, self.output) {
            plan.write(id, &dir)?;
            report["holdout"] = json!(id);
            report["output"] = json!(dir);
        }
        super::print_measured(report, start)
    }
}

#[cfg(feature = "train")]
#[derive(clap::Args)]
pub(super) struct Backtest {
    /// YAML or TOML recipe. Use data.train only. No validation file needed.
    config: PathBuf,
    #[command(flatten)]
    windows: Windows,
    /// Positive number of earlier units to select each checkpoint.
    #[arg(long)]
    selection_rows: u64,
    /// Also score the test windows with these numeric row weights.
    #[arg(long)]
    weight_column: Option<String>,
    /// Export out-of-fold.csv with just the test rows in source order.
    #[arg(long)]
    out_of_fold: bool,
    /// New directory for all splits, models and report.json.
    #[arg(long)]
    run: PathBuf,
}

#[cfg(feature = "train")]
impl Backtest {
    pub(super) fn run(self) -> Result<()> {
        let (axis, options, unit) = self.windows.settings(self.selection_rows);
        let plan = CsvTimeFolds::from_recipe_with_unit(self.config, axis, options, unit)?;
        // Keep normal Ctrl-C handling during the read-only clock scans.
        // From here on a cooperative stop can clean up staged files.
        let stop = super::interrupt_flag()?;
        let outputs = tabrivet::BacktestOptions {
            weight_column: self.weight_column.as_deref(),
            out_of_fold: self.out_of_fold,
            interrupt: Some(&stop),
        };
        super::print_json(&plan.backtest_with(self.run, outputs)?)
    }
}
