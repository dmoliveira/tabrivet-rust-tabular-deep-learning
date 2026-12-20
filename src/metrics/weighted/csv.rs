use super::{WeightedReport, WeightedScores};
use crate::data::{AlignedCsv, GroupCounts, parse_weight};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

/// Prediction columns in a combined CSV or the separate score file.
#[derive(Clone, Copy, Debug)]
pub enum PredictionColumns<'a> {
    /// Original-unit prediction.
    Regression(&'a str),
    /// Positive predicted rate.
    Poisson(&'a str),
    /// Original-unit prediction and the fitted quantile in `(0, 1)`.
    Quantile { column: &'a str, quantile: f64 },
    /// One probability column per class, in ID order, including both
    /// binary classes. The first maximum determines the predicted ID.
    Probabilities(&'a [&'a str]),
}

/// Score external predictions with optional row weights. Both targets and
/// predictions are read as `f64` from strictly quoted UTF-8 CSVs.
///
/// ```
/// use tabrivet::{PredictionColumns, PredictionCsv};
/// # let dir = tempfile::tempdir()?;
/// # let input = dir.path().join("example.csv");
/// # std::fs::write(&input, "label,w,no,yes\n0,1,0.8,0.2\n1,3,0.4,0.6\n")?;
/// let mut csv = PredictionCsv::new("label", PredictionColumns::Probabilities(&["no", "yes"]));
/// csv.weight_column = Some("w");
/// let result = csv.report(&input)?;
/// assert_eq!(result.report.weight_sum, 4.);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PredictionCsv<'a> {
    pub target: &'a str,
    pub prediction: PredictionColumns<'a>,
    /// Optional weight in the labeled input. Defaults to one per row.
    pub weight_column: Option<&'a str>,
    /// Optional separate prediction CSV in the same row order.
    pub scores: Option<&'a Path>,
    /// Compare nonblank IDs exactly in both files. Use a unique ID per
    /// row; uniqueness is not checked. Without this, rows pair by position.
    pub row_id: Option<&'a str>,
}

/// Metrics and SHA-256 hashes of the complete files consumed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PredictionCsvReport {
    #[serde(flatten)]
    pub report: WeightedReport,
    pub input_sha256: String,
    /// `None` for a combined CSV.
    pub scores_sha256: Option<String>,
    /// `None` for unit weights.
    pub weight_column: Option<String>,
}

/// Pooled metrics with total weight one per distinct group. The report
/// contains the group column name and count, never the individual IDs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EqualGroupReport {
    #[serde(flatten)]
    pub report: WeightedReport,
    pub group_column: String,
    pub groups: usize,
    pub input_sha256: String,
    /// `None` for a combined CSV.
    pub scores_sha256: Option<String>,
}

impl<'a> PredictionCsv<'a> {
    /// Use a single file and unit weights by default.
    pub fn new(target: &'a str, prediction: PredictionColumns<'a>) -> Self {
        Self {
            target,
            prediction,
            weight_column: None,
            scores: None,
            row_id: None,
        }
    }

    /// Read one aligned record at a time. Numeric fields are trimmed.
    /// Validate every row including those with zero weight.
    pub fn report(&self, input: &Path) -> Result<PredictionCsvReport> {
        self.report_aligned(AlignedCsv::open(input, self.scores, self.row_id)?, None)
    }

    /// Give each group in the labeled input one vote, even if its rows
    /// are interleaved. Cannot be combined with `weight_column`. Aggregates
    /// rows with weights `1 / group_size` **before** computing metrics such
    /// as RMSE or macro F1, not by averaging the finalized group metrics.
    ///
    /// Reads `input` twice and checks that its digest is unchanged. Reads
    /// any separate `scores` once, applying the usual row alignment checks.
    /// Uses the exact ID rules and memory bounds of [`crate::data::CsvFolds`]
    /// with 1–262,144 groups and at most 1,000,000 rows per group.
    ///
    /// ```
    /// use tabrivet::{Metrics, PredictionColumns, PredictionCsv};
    /// let csv = PredictionCsv::new("minutes", PredictionColumns::Regression("forecast"));
    /// let stops = csv.report_equal_groups("examples/stops/train.csv".as_ref(), "stop")?;
    /// assert_eq!(stops.groups, 2);
    /// assert!(matches!(stops.report.metrics, Metrics::Regression { rmse: 5., .. }));
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn report_equal_groups(&self, input: &Path, group: &str) -> Result<EqualGroupReport> {
        ensure!(
            self.weight_column.is_none(),
            "equal groups cannot be combined with weight_column"
        );
        ensure!(group != self.target, "group column must differ from target");
        let counts = GroupCounts::for_weights(input, group)?;
        let csv = AlignedCsv::open(input, self.scores, self.row_id)?;
        let scored = self.score(csv, None, Some((group, &counts)))?;
        Ok(EqualGroupReport {
            groups: counts.verified_len(&scored.input_sha256)?,
            group_column: group.to_owned(),
            report: scored.report,
            input_sha256: scored.input_sha256,
            scores_sha256: scored.scores_sha256,
        })
    }

    pub(crate) fn report_aligned(
        &self,
        csv: AlignedCsv<'_>,
        predicted_class: Option<usize>,
    ) -> Result<PredictionCsvReport> {
        self.score(csv, predicted_class, None)
    }

    fn score(
        &self,
        csv: AlignedCsv<'_>,
        predicted_class: Option<usize>,
        groups: Option<(&str, &GroupCounts)>,
    ) -> Result<PredictionCsvReport> {
        use PredictionColumns::*;
        let target = csv.label(self.target)?;
        enum Source<'b> {
            Explicit(&'b str),
            Group(&'b GroupCounts),
        }
        let weight = match (self.weight_column, groups) {
            (_, Some((name, counts))) => Some((csv.label(name)?, Source::Group(counts))),
            (Some(name), None) => {
                ensure!(name != self.target, "weight column must differ from target");
                Some((csv.label(name)?, Source::Explicit(name)))
            }
            (None, None) => None,
        };
        let (mut scores, names) = match &self.prediction {
            Regression(name) => (WeightedScores::regression(), std::slice::from_ref(name)),
            Poisson(name) => (WeightedScores::poisson(), std::slice::from_ref(name)),
            Quantile { column, quantile } => (
                WeightedScores::quantile(*quantile)?,
                std::slice::from_ref(column),
            ),
            Probabilities(names) => (WeightedScores::classification(names.len())?, *names),
        };
        let mut indices = Vec::with_capacity(names.len());
        for name in names {
            let i = csv.score(name)?;
            ensure!(!indices.contains(&i), "duplicate prediction column {name}");
            ensure!(
                csv.separate() || (i != target && weight.as_ref().is_none_or(|(w, _)| *w != i)),
                "combined prediction columns must differ from target, weight and group"
            );
            indices.push(i);
        }
        let mut values = vec![0.; indices.len()];
        let (input_sha256, scores_sha256) = csv.visit(|row, fields, predictions| {
            let w = match &weight {
                None => 1.,
                Some((i, Source::Explicit(name))) => parse_weight(fields.field(*i), row, name)?,
                Some((i, Source::Group(counts))) => counts.weight(fields.raw_field(*i), row)?,
            };
            let y = fields
                .field(target)
                .parse::<f64>()
                .with_context(|| format!("data row {row}: invalid target"))?;
            for (&i, value) in indices.iter().zip(&mut values) {
                *value = predictions.field(i).parse::<f64>().with_context(|| {
                    format!("data row {row}: invalid prediction in column {}", i + 1)
                })?;
            }
            if values.len() == 1 {
                scores.push(y, values[0], w)
            } else {
                ensure!(
                    y >= 0. && y < values.len() as f64 && y.fract() == 0.,
                    "data row {row}: expected an integer class ID in 0..{}",
                    values.len()
                );
                if let Some(column) = predicted_class {
                    // The exported class came from logits. Two distinct
                    // logits may round to identical maximum probabilities.
                    let label = predictions.raw_field(column);
                    ensure!(
                        label.parse::<usize>().is_ok_and(|i| {
                            i < values.len()
                                && label == itoa::Buffer::new().format(i)
                                && values.iter().all(|&v| v <= values[i])
                        }),
                        "data row {row}: invalid predicted class or probability maximum"
                    );
                }
                scores.push_probabilities(y as usize, &values, w)
            }
            .with_context(|| format!("data row {row}"))
        })?;
        Ok(PredictionCsvReport {
            report: scores.finish()?,
            input_sha256,
            scores_sha256,
            weight_column: self.weight_column.map(str::to_owned),
        })
    }
}
