use anyhow::{Context, Result};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    Config,
    data::{CsvTimeFolds, TimeAxis, TimeOrder, TimeSplit},
};

#[derive(clap::Args)]
pub(super) struct Args {
    /// YAML or TOML recipe. Split data.train only. Requires --selection-rows.
    #[arg(
        required_unless_present = "input",
        conflicts_with = "input",
        requires = "selection_rows"
    )]
    config: Option<PathBuf>,
    /// Alternatively, split a raw CSV without a training recipe.
    #[arg(long)]
    input: Option<PathBuf>,
    /// Column of strictly increasing label times.
    #[arg(long)]
    time: String,
    /// Check that earlier labels are available at the next window's first forecast.
    #[arg(long)]
    origin: Option<String>,
    /// Fixed-width byte order or signed integer order for both clock columns.
    #[arg(long, value_enum, default_value = "text")]
    time_order: TimeOrder,
    /// Number of adjacent evaluation windows (2–1024).
    #[arg(long, default_value_t = 5)]
    folds: usize,
    /// Evaluation rows per fold. Defaults to floor(rows / (folds + 1)).
    #[arg(long)]
    test_rows: Option<u64>,
    /// Earlier rows reserved for checkpoint selection, separate from test.
    #[arg(long)]
    selection_rows: Option<u64>,
    /// Rows omitted before test and, when present, before selection.
    #[arg(long, default_value_t = 0)]
    gap: u64,
    /// Keep this many training rows at most. By default use all earlier history.
    #[arg(long)]
    max_train_rows: Option<u64>,
    /// Zero-based evaluation window. Omit to preview all ranges.
    #[arg(long, requires = "output")]
    holdout: Option<usize>,
    /// New directory for train.csv, test.csv and optional validation.csv and config.yaml.
    #[arg(short, long, requires = "holdout")]
    output: Option<PathBuf>,
}

impl Args {
    pub(super) fn run(self) -> Result<()> {
        let start = Instant::now();
        let axis = TimeAxis {
            time: self.time,
            origin: self.origin,
            order: self.time_order,
        };
        let options = TimeSplit {
            folds: self.folds,
            test_rows: self.test_rows,
            selection_rows: self.selection_rows.unwrap_or(0),
            max_train_rows: self.max_train_rows,
            gap: self.gap,
        };
        let plan = if let Some(path) = self.config {
            CsvTimeFolds::from_config(&Config::load(&path)?, axis, options)?
        } else {
            CsvTimeFolds::from_csv(&self.input.context("missing --input")?, axis, options)?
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
