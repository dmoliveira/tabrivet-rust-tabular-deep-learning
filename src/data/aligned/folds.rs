//! Reuse the ordinary CSV scorers. The extra checks apply only to a
//! completed run, never implicitly to an external predictions file.
mod check;
pub mod repeated;
pub(super) use check::Check;

use super::AlignedCsv;
use crate::{
    Metrics, PredictionColumns, PredictionCsv, PredictionCsvReport, RankingCsv, RankingCsvReport,
    data::{CsvTimeFolds, Dataset, TimeAxis, TimeSplit, TimeUnit, TimeWindow},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

const CSV: &str = "out-of-fold.csv";
const REPORT_LIMIT: u64 = 16 * 1024 * 1024;

/// Identity of the optional source-ordered `out-of-fold.csv`. Use
/// `source_row` to locate the original one-based record in `data.train`.
/// Grouped runs cover the entire file; backtests cover the test suffix.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoldPredictions {
    /// Output location recorded at fit time. [`FoldExport`] uses the
    /// local file beside the report, so the run can be moved.
    pub path: PathBuf,
    /// Scored records, excluding the header.
    pub rows: u64,
    /// Actual CSV bytes, including the header.
    pub bytes: u64,
    /// SHA-256 of those same bytes.
    pub sha256: String,
}

// Read only the report fields used by the scorer. Do not follow any
// artifact path from the report or deserialize a trained model.
#[derive(Debug, Deserialize)]
struct Holdout {
    fold: usize,
    outer: Dataset,
    window: Option<TimeWindow>,
}

#[derive(Debug, Deserialize)]
struct Report {
    source: Dataset,
    out_of_fold: FoldPredictions,
    group: Option<String>,
    axis: Option<TimeAxis>,
    options: Option<TimeSplit>,
    folds: Vec<Holdout>,
    pooled: Metrics,
}

impl Report {
    fn timestamp_groups(&self) -> Option<u64> {
        self.options.and(self.source.groups)
    }

    // Each cut in distinct-time units must map consistently to one
    // physical offset. Check the actual timestamps when the CSV is open.
    fn timestamp_windows(&self, options: TimeSplit, groups: u64) -> Result<Vec<TimeWindow>> {
        use std::collections::BTreeMap;
        ensure!(
            self.axis.is_some() && groups <= self.source.rows,
            "invalid timestamp count or axis"
        );
        let mut cuts = BTreeMap::from([(0, 0), (groups, self.source.rows)]);
        let mut physical = Vec::new();
        for (part, logical) in self.folds.iter().zip(options.plan(groups)?) {
            let w = part.window.as_ref().context("missing backtest window")?;
            let selection = w.selection.as_ref().context("missing selection window")?;
            for (a, b) in [
                (&logical.train, &w.train),
                (
                    logical.selection.as_ref().context("missing selection")?,
                    selection,
                ),
                (&logical.test, &w.test),
            ] {
                for (time, row) in [(a.start, b.start), (a.end, b.end)] {
                    ensure!(
                        *cuts.entry(time).or_insert(row) == row,
                        "inconsistent timestamp boundary"
                    );
                }
            }
            physical.push(w.clone());
        }
        let mut last = (0, 0);
        for (time, row) in cuts {
            ensure!(
                row.checked_sub(last.1).is_some_and(|n| n >= time - last.0),
                "not enough records for the declared timestamps"
            );
            last = (time, row);
        }
        Ok(physical)
    }

    fn validate(&self) -> Result<()> {
        let rows = self.source.rows;
        let n = self.out_of_fold.rows;
        ensure!(
            (2..=1024).contains(&self.folds.len())
                && (1..=rows).contains(&n)
                && self.pooled.rows() == n
                && self.pooled.valid_values(),
            "invalid pooled score or fold counts"
        );
        let windows = match (&self.group, self.options) {
            (None, Some(options)) => {
                ensure!(
                    options.folds == self.folds.len()
                        && options.selection_rows > 0
                        && !matches!(self.pooled, Metrics::Ranking { .. }),
                    "invalid backtest options"
                );
                Some(if let Some(groups) = self.timestamp_groups() {
                    self.timestamp_windows(options, groups)?
                } else {
                    options.plan(rows)?
                })
            }
            (Some(group), None) => {
                ensure!(
                    !group.is_empty() && self.source.groups.is_some() && n == rows,
                    "expected grouped predictions for the entire source"
                );
                None
            }
            _ => bail!("expected either grouped folds or chronological windows"),
        };
        let mut remaining = n;
        let mut groups = self.group.as_ref().and(self.source.groups).unwrap_or(0);
        for (id, part) in self.folds.iter().enumerate() {
            let size = part.outer.rows;
            ensure!(part.fold == id && size > 0, "invalid fold {id}");
            if let Some(expected) = &windows {
                let w = &expected[id];
                ensure!(
                    part.window.as_ref() == Some(w)
                        && size == w.test.end - w.test.start
                        && part.outer.groups.is_none(),
                    "incorrect test window for fold {id}"
                );
            } else {
                let count = part.outer.groups.context("missing held-out group count")?;
                ensure!(
                    part.window.is_none() && (1..=size).contains(&count),
                    "invalid grouped holdout {id}"
                );
                groups = groups.checked_sub(count).context("extra held-out groups")?;
            }
            remaining = remaining.checked_sub(size).context("extra held-out rows")?;
        }
        ensure!(remaining == 0 && groups == 0, "incomplete fold coverage");
        Ok(())
    }
}

/// Rescore a completed `backtest` or `cross-validate` run with
/// `--out-of-fold`. Requires the original training CSV, `report.json` and
/// `out-of-fold.csv` only. Available without the `train` feature.
///
/// The report supplies the objective and expected file identities. Supply
/// the original target column yourself. Scoring checks both full CSV hashes,
/// every one-based source position, the test windows and the ordered contents
/// of each held-out fold before returning any result. Timestamp groups
/// require additional clock scans to replay the boundaries.
///
/// ```no_run
/// use tabrivet::FoldExport;
/// let run = FoldExport::open("runs/weeks")?;
/// let scores = run.score_predictions("examples/energy/train.csv", "appliances_wh", None)?;
/// assert_eq!(run.first_source_row(), 7630);
/// assert_eq!(scores.report.metrics.rows(), 5040);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug)]
pub struct FoldExport {
    path: PathBuf,
    report: Report,
}

impl FoldExport {
    /// Read the completed report (at most 16 MiB). CSV verification is
    /// part of scoring, so even a later change to either file is detected.
    pub fn open(run: impl AsRef<Path>) -> Result<Self> {
        let run = run.as_ref();
        let report: Report = Self::read_report(run)?;
        report.validate()?;
        Ok(Self {
            path: run.join(CSV),
            report,
        })
    }

    fn read_report<T: serde::de::DeserializeOwned>(run: &Path) -> Result<T> {
        let file = File::open(run.join("report.json")).context("cannot open fold report.json")?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.len() <= REPORT_LIMIT,
            "expected a regular fold report of at most 16 MiB"
        );
        let mut reader = BufReader::new(file.take(REPORT_LIMIT + 1));
        let report = serde_json::from_reader(&mut reader)
            .context("invalid fold report: use a completed run with --out-of-fold")?;
        ensure!(reader.get_ref().limit() > 0, "oversized fold report");
        Ok(report)
    }

    /// Identity of the entire original training file, including history.
    pub fn source(&self) -> &Dataset {
        &self.report.source
    }

    /// Expected identity of the predictions before opening the CSV.
    pub fn predictions(&self) -> &FoldPredictions {
        &self.report.out_of_fold
    }

    /// First scored data record, counting from one. The last record is
    /// always `source().rows`.
    pub fn first_source_row(&self) -> u64 {
        self.source().rows - self.predictions().rows + 1
    }

    /// Number of models that supplied predictions.
    pub fn folds(&self) -> usize {
        self.report.folds.len()
    }

    /// Unweighted pooled scores recorded by the original fit. These use
    /// model precision and logits rather than the exported decimals.
    pub fn pooled(&self) -> &Metrics {
        &self.report.pooled
    }

    fn aligned(&self, input: &Path) -> Result<(AlignedCsv<'_>, Vec<String>)> {
        if self.report.timestamp_groups().is_some() {
            let plan = CsvTimeFolds::from_csv_with_unit(
                input,
                self.report.axis.clone().context("missing time axis")?,
                self.report.options.context("missing time options")?,
                TimeUnit::Timestamps,
            )?;
            let summary = plan.summary();
            ensure!(
                summary.input == self.report.source
                    && self
                        .report
                        .folds
                        .iter()
                        .map(|f| f.window.as_ref())
                        .eq(summary.windows.iter().map(Some)),
                "timestamp boundaries differ from fold report"
            );
        }
        let mut csv = AlignedCsv::open(input, Some(&self.path), None)?;
        let (check, names) = Check::new(self, &csv)?;
        csv.folds = Some(check);
        Ok((csv, names))
    }

    /// Rescore all held-out rows with [`PredictionCsv`] arithmetic. Use
    /// `None` for unit weights, or a column in the source. Only scored
    /// rows need numeric targets and weights; at least one must have
    /// positive weight. This computes one pooled result, not a weekly mean.
    pub fn score_predictions(
        &self,
        input: impl AsRef<Path>,
        target: &str,
        weight_column: Option<&str>,
    ) -> Result<PredictionCsvReport> {
        let (csv, names) = self.aligned(input.as_ref())?;
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        let predicted_class = (!names.is_empty())
            .then(|| csv.score("prediction"))
            .transpose()?;
        let columns = match *self.pooled() {
            Metrics::Regression { .. } => PredictionColumns::Regression("prediction"),
            Metrics::Poisson { .. } => PredictionColumns::Poisson("prediction"),
            Metrics::Quantile { quantile, .. } => PredictionColumns::Quantile {
                column: "prediction",
                quantile,
            },
            Metrics::Classification { .. } => PredictionColumns::Probabilities(&names),
            Metrics::Ranking { .. } => bail!("use score_ranking for a ranking run"),
        };
        let mut scorer = PredictionCsv::new(target, columns);
        scorer.weight_column = weight_column;
        scorer.report_aligned(csv, predicted_class)
    }

    /// Rescore a grouped ranking run. Use the recorded query column, all
    /// original candidates and the requested [`crate::RankingReport`] cutoffs.
    ///
    /// ```no_run
    /// use tabrivet::FoldExport;
    /// let run = FoldExport::open("runs/diner-folds")?;
    /// let result = run.score_ranking("examples/restaurants/train.csv", "rating", &[1, 5])?;
    /// println!("MAP@5: {}", result.report.at_k[1].map);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn score_ranking(
        &self,
        input: impl AsRef<Path>,
        target: &str,
        cutoffs: &[usize],
    ) -> Result<RankingCsvReport> {
        let Metrics::Ranking { groups, .. } = *self.pooled() else {
            bail!("use score_predictions for a non-ranking run");
        };
        let group = self
            .report
            .group
            .as_deref()
            .context("missing query column")?;
        let (csv, _) = self.aligned(input.as_ref())?;
        let scores = RankingCsv::new(group, target).report_aligned(csv, cutoffs)?;
        ensure!(
            self.source().groups == Some(groups)
                && matches!(scores.report.metrics, Metrics::Ranking { groups: n, .. } if n == groups),
            "query count differs from fold report"
        );
        Ok(scores)
    }
}
