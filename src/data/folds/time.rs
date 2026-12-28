//! Expanding or capped training history, with optional early stopping.
mod clock;
mod labels;
#[cfg(feature = "train")]
mod snapshot;
#[cfg(test)]
mod tests;

use super::file::{publish, write_row};
use crate::{Config, data::Dataset};
use anyhow::{Context, Result, ensure};
pub use clock::{TimeAxis, TimeOrder};
use csv::Writer;
pub use labels::{LabelAudit, LabelCounts, LabelReport, LabelWindow};
use serde::{Deserialize, Serialize};
use std::{
    ops::Range,
    path::{Path, PathBuf},
};

/// Unit for every window size, gap and training cap. Returned ranges
/// always count physical CSV records, including in timestamp mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum TimeUnit {
    /// One physical record per target time. Reject equal times.
    #[default]
    Rows,
    /// Keep all records with equal target times together. Each distinct
    /// target time counts once, regardless of the number of records.
    Timestamps,
}

/// Sizes in rows by default, or distinct times with [`TimeUnit::Timestamps`].
/// The spacing of observations does not affect the split. By default make five
/// two-way splits, each test covering `rows / 6` observations. Any
/// remainder goes to the initial training prefix.
///
/// ```
/// use tabrivet::data::TimeSplit;
/// let options = TimeSplit {
///     folds: 2, test_rows: Some(3), gap: 1, selection_rows: 2,
///     max_train_rows: Some(4),
/// };
/// let windows = options.plan(15)?;
/// assert_eq!(windows[0].train, 1..5);
/// assert_eq!(windows[0].selection, Some(6..8));
/// assert_eq!(windows[0].test, 9..12);
/// assert_eq!(windows[1].train, 4..8);
/// assert_eq!(windows[1].test, 12..15);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeSplit {
    /// Number of adjacent, disjoint evaluation windows (2–1,024).
    pub folds: usize,
    /// Length of one test window. `None` uses `rows / (folds + 1)`.
    pub test_rows: Option<u64>,
    /// Rows omitted before each test and, when present, before selection.
    pub gap: u64,
    /// Reserve this many earlier rows to choose a checkpoint. Zero omits
    /// this step for already-fitted or externally controlled workflows.
    pub selection_rows: u64,
    /// Keep at most this many most recent training rows after removing
    /// selection and gaps. `None` uses all available history.
    pub max_train_rows: Option<u64>,
}

impl Default for TimeSplit {
    fn default() -> Self {
        Self {
            folds: 5,
            test_rows: None,
            gap: 0,
            selection_rows: 0,
            max_train_rows: None,
        }
    }
}

/// Zero-based, end-exclusive data row indices. The header has no index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeWindow {
    /// Fit preprocessing and model parameters here.
    pub train: Range<u64>,
    /// Choose a checkpoint here, never on `test`.
    pub selection: Option<Range<u64>>,
    /// Evaluate the chosen model here.
    pub test: Range<u64>,
}

impl TimeSplit {
    fn validate(&self) -> Result<()> {
        ensure!((2..=1024).contains(&self.folds), "expected 2 to 1024 folds");
        ensure!(self.test_rows != Some(0), "test size must be positive");
        ensure!(
            self.max_train_rows != Some(0),
            "training cap must be positive"
        );
        Ok(())
    }

    /// Plan from the end of an ordered sequence. Each fold uses only
    /// earlier observations. A later training window may include rows
    /// evaluated in a previous fold. Requires at least one training row
    /// in the first fold. Uses space proportional to the number of folds.
    pub fn plan(&self, rows: u64) -> Result<Vec<TimeWindow>> {
        self.validate()?;
        let folds = self.folds as u64;
        let size = self.test_rows.unwrap_or(rows / (folds + 1));
        let required = "not enough rows for train, selection, gaps and test windows";
        ensure!(size > 0, "{required}");
        let first = size
            .checked_mul(folds)
            .and_then(|n| rows.checked_sub(n))
            .context(required)?;
        let end = first.checked_sub(self.gap).context(required)?;
        let train_end = if self.selection_rows > 0 {
            end.checked_sub(self.selection_rows)
                .and_then(|n| n.checked_sub(self.gap))
                .context(required)?
        } else {
            end
        };
        ensure!(train_end > 0, "{required}");
        // All endpoints are bounded by first + folds * size == rows.
        Ok((0..folds)
            .map(|i| {
                let step = i * size;
                let stop = train_end + step;
                let start = stop.saturating_sub(self.max_train_rows.unwrap_or(u64::MAX));
                TimeWindow {
                    train: start..stop,
                    selection: (self.selection_rows > 0)
                        .then(|| end - self.selection_rows + step..end + step),
                    test: first + step..first + step + size,
                }
            })
            .collect())
    }
}

/// Checked time split, including a fingerprint of the entire input.
#[derive(Debug, Serialize)]
pub struct TimeSummary {
    /// `groups` counts distinct target times in timestamp mode only.
    pub input: Dataset,
    pub axis: TimeAxis,
    pub options: TimeSplit,
    /// Oldest evaluation window first.
    pub windows: Vec<TimeWindow>,
}

/// Stream a time-ordered CSV. Rows are never sorted or shuffled. Supplying
/// an origin column also checks that no preceding label arrives after
/// the next split's first prediction. The gaps are not inferred.
///
/// ```
/// use tabrivet::{Config, data::{CsvTimeFolds, TimeAxis, TimeSplit}};
/// let config = Config::load("examples/energy/forecast.yaml".as_ref())?;
/// let axis = TimeAxis::new("target_time").with_origin("origin_time");
/// let options = TimeSplit {
///     test_rows: Some(1008), selection_rows: 1008, gap: 5,
///     ..Default::default()
/// };
/// let plan = CsvTimeFolds::from_config(&config, axis, options)?;
/// let first = &plan.summary().windows[0];
/// assert_eq!(first.train, 0..6611);
/// assert_eq!(first.test, 7629..8637);
/// let tmp = tempfile::tempdir()?;
/// plan.write(0, &tmp.path().join("week"))?;
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug)]
pub struct CsvTimeFolds {
    path: PathBuf,
    summary: TimeSummary,
    config: Option<Config>,
}

impl CsvTimeFolds {
    /// Read only the clock columns for planning. Validate CSV syntax, row
    /// widths and UTF-8 everywhere, including gaps and unused history.
    pub fn from_csv(path: &Path, axis: TimeAxis, options: TimeSplit) -> Result<Self> {
        Self::from_csv_with_unit(path, axis, options, TimeUnit::Rows)
    }

    /// Choose the unit for every size in `options`. In timestamp mode
    /// even `test_rows` and `selection_rows` count distinct target times.
    pub fn from_csv_with_unit(
        path: &Path,
        axis: TimeAxis,
        options: TimeSplit,
        unit: TimeUnit,
    ) -> Result<Self> {
        options.validate()?;
        let path = path
            .canonicalize()
            .with_context(|| format!("cannot open {}", path.display()))?;
        let input = axis.inspect(&path, unit)?;
        let windows = if let Some(times) = input.groups {
            let mut windows = options.plan(times).context(
                "not enough distinct target times for train, selection, gaps and test windows",
            )?;
            axis.expand(&path, &input, &mut windows)?;
            windows
        } else {
            options.plan(input.rows)?
        };
        if axis.origin.is_some() {
            axis.check_boundaries(&path, &input, &windows)?;
        }
        Ok(Self {
            path,
            summary: TimeSummary {
                input,
                axis,
                options,
                windows,
            },
            config: None,
        })
    }

    /// Read a YAML or TOML recipe with only `data.train`. If present,
    /// `data.validation` is ignored: each selection window supplies its
    /// own validation file. All other [`Self::from_config`] checks apply.
    ///
    /// ```
    /// use tabrivet::data::{CsvTimeFolds, TimeAxis, TimeSplit};
    /// let plan = CsvTimeFolds::from_recipe(
    ///     "examples/energy/forecast.yaml",
    ///     TimeAxis::new("target_time").with_origin("origin_time"),
    ///     TimeSplit { test_rows: Some(1008), selection_rows: 1008, gap: 5, ..Default::default() },
    /// )?;
    /// assert_eq!(plan.summary().windows[0].test.start, 7629);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn from_recipe(path: impl AsRef<Path>, axis: TimeAxis, options: TimeSplit) -> Result<Self> {
        Self::from_recipe_with_unit(path, axis, options, TimeUnit::Rows)
    }

    /// Like [`Self::from_recipe`], with an explicit unit for all lengths.
    pub fn from_recipe_with_unit(
        path: impl AsRef<Path>,
        axis: TimeAxis,
        options: TimeSplit,
        unit: TimeUnit,
    ) -> Result<Self> {
        Self::from_config_with_unit(
            &crate::data::source_recipe::load(path.as_ref())?,
            axis,
            options,
            unit,
        )
    }

    /// Partition `data.train` only. Require an independent selection window
    /// for the recipe's validation file. Clock columns are audit keys, not
    /// features, weights or labels. For ranking use [`super::CsvFolds`]
    /// instead: a time boundary could cut a query in two.
    pub fn from_config(config: &Config, axis: TimeAxis, options: TimeSplit) -> Result<Self> {
        Self::from_config_with_unit(config, axis, options, TimeUnit::Rows)
    }

    /// Like [`Self::from_config`], with an explicit unit for all lengths.
    /// Select [`TimeUnit::Timestamps`] for repeated, ordered target times.
    pub fn from_config_with_unit(
        config: &Config,
        axis: TimeAxis,
        options: TimeSplit,
        unit: TimeUnit,
    ) -> Result<Self> {
        config.validate()?;
        ensure!(
            options.selection_rows > 0,
            "a recipe requires positive --selection-rows"
        );
        let schema = &config.schema;
        ensure!(schema.group.is_none(), "use whole-query folds for ranking");
        for key in std::iter::once(&axis.time).chain(&axis.origin) {
            ensure!(
                *key != schema.target
                    && !schema.features.contains(key)
                    && !schema.categorical.contains(key)
                    && config.training.weight_column.as_ref() != Some(key),
                "time column {key} must be separate from targets, inputs and weights"
            );
        }
        let mut result = Self::from_csv_with_unit(&config.data.train, axis, options, unit)?;
        result.config = Some(config.clone());
        Ok(result)
    }

    /// Inspect the windows without materializing any splits.
    pub fn summary(&self) -> &TimeSummary {
        &self.summary
    }

    #[cfg(feature = "train")]
    pub(crate) fn recipe(&self) -> Result<&Config> {
        self.config
            .as_ref()
            .context("backtesting requires CsvTimeFolds::from_recipe or CsvTimeFolds::from_config")
    }

    /// Write `train.csv`, `test.csv` and, if selection is enabled,
    /// `validation.csv` to a new directory. For a recipe also write
    /// `config.yaml` and inspect the training and selection files. The test
    /// labels do not participate in that check. Reject any source change
    /// before publishing the directory, even outside the requested window.
    pub fn write(&self, holdout: usize, output: &Path) -> Result<()> {
        let w = self
            .summary
            .windows
            .get(holdout)
            .context("holdout fold out of range")?;
        publish(output, holdout, self.config.as_ref(), |dir| {
            let source = clock::Source::open(&self.path, &self.summary.axis)?;
            let open = |name| -> Result<_> {
                let mut out = Writer::from_path(dir.join(name))?;
                write_row(&mut out, source.header()?)?;
                Ok(out)
            };
            let mut train = open("train.csv")?;
            let mut selection = w
                .selection
                .as_ref()
                .map(|r| open("validation.csv").map(|out| (r, out)))
                .transpose()?;
            let mut test = open("test.csv")?;
            let input = source.scan(|i, fields, _, _| {
                if w.train.contains(&i) {
                    write_row(&mut train, fields)?;
                } else if let Some((range, out)) = &mut selection
                    && range.contains(&i)
                {
                    write_row(out, fields)?;
                } else if w.test.contains(&i) {
                    write_row(&mut test, fields)?;
                }
                Ok(())
            })?;
            ensure!(
                clock::same_input(&self.summary.input, &input),
                "CSV changed since planning time folds"
            );
            for out in [train, test]
                .into_iter()
                .chain(selection.map(|(_, out)| out))
            {
                out.into_inner()?.sync_all()?;
            }
            Ok(())
        })
    }
}
