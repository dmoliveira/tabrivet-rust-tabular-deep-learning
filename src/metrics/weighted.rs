//! Global row weights for evaluation, independent of optimizer batches.
mod binary_ap;
mod csv;
mod diagnostics;
pub use binary_ap::{WeightedBinaryReport, WeightedBinaryScores};
pub use diagnostics::{
    GroupedRegressionReport, GroupedRegressionScores, RegressionReport, RegressionScores,
};
mod numeric;
#[cfg(test)]
mod tests;

use super::{
    Metrics, best_class, class_loss,
    report::{Input, validate_logits, validate_probabilities},
};
use crate::{
    Task,
    data::{self, Profile},
    model::Network,
};
use anyhow::{Result, bail, ensure};
pub use csv::{EqualGroupReport, PredictionColumns, PredictionCsv, PredictionCsvReport};
use numeric::Numeric;
use serde::Serialize;
use std::path::Path;

/// Metrics normalized once over the entire stream. [`Metrics::rows`] counts
/// physical rows, including those with weight zero. All scores use only
/// positive weights. R² is `None` for a constant positive-weight target.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WeightedReport {
    #[serde(flatten)]
    pub metrics: Metrics,
    pub positive_rows: u64,
    pub zero_rows: u64,
    pub weight_sum: f64,
    pub min_positive: f64,
    pub max_weight: f64,
    /// Kish effective rows, `(sum w)² / sum(w²)`. Measures concentration,
    /// not the number of independent observations.
    pub effective_rows: f64,
}

// Compensate the running totals: valid weights can differ by 10^12.
#[derive(Clone, Copy, Default)]
struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, term: f64) {
        let y = term - self.correction;
        let next = self.value + y;
        self.correction = (next - self.value) - y;
        self.value = next;
    }
}

#[derive(Default)]
struct Class {
    actual: Sum,
    predicted: Sum,
    hits: Sum,
}

impl Class {
    fn f1(&self) -> f64 {
        let denominator = self.actual.value + self.predicted.value;
        if denominator == 0. {
            0.
        } else {
            2. * self.hits.value / denominator
        }
    }
}

enum Outcome {
    Number(Numeric),
    Classes {
        counts: Vec<Class>,
        input: Option<Input>,
        loss: Sum,
        correct: Sum,
    },
}

/// Score a stream of predictions in original units. Keep one accumulator
/// across batches. Weights are `0` or in `[1e-6, 1e6]`; invalid rows do
/// not consume a position. Zero-weight rows must still be valid. Memory is
/// constant for scalar predictions and linear in the number of classes.
///
/// ```
/// use tabrivet::{Metrics, WeightedScores};
/// let mut s = WeightedScores::regression();
/// s.push(3., 6., 1.)?;
/// s.push(9., 6., 3.)?;
/// let report = s.finish()?;
/// assert_eq!(report.weight_sum, 4.);
/// assert_eq!(report.effective_rows, 1.6);
/// assert!(matches!(report.metrics, Metrics::Regression { rmse: 3., .. }));
///
/// let mut s = WeightedScores::classification(2)?;
/// s.push_probabilities(0, &[0.75, 0.25], 0.5)?;
/// s.push_probabilities(1, &[0.75, 0.25], 1.5)?;
/// assert!(matches!(s.finish()?.metrics, Metrics::Classification { accuracy: 0.25, .. }));
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct WeightedScores {
    outcome: Outcome,
    rows: u64,
    positive: u64,
    min: f64,
    max: f64,
    mass: Sum,
    squares: Sum,
}

impl WeightedScores {
    fn new(outcome: Outcome) -> Self {
        Self {
            outcome,
            rows: 0,
            positive: 0,
            min: f64::INFINITY,
            max: 0.,
            mass: Sum::default(),
            squares: Sum::default(),
        }
    }

    /// RMSE, MAE and R² in the original target space.
    pub fn regression() -> Self {
        Self::new(Outcome::Number(Numeric::regression()))
    }

    /// Mean Poisson deviance, RMSE and MAE. Supply rates, not logits.
    pub fn poisson() -> Self {
        Self::new(Outcome::Number(Numeric::poisson()))
    }

    /// Pinball loss and the weight fraction at or below the prediction.
    pub fn quantile(q: f64) -> Result<Self> {
        ensure!(q > 0. && q < 1., "expected a quantile in (0, 1)");
        Ok(Self::new(Outcome::Number(Numeric::quantile(q))))
    }

    /// Log loss, accuracy and macro F1. F1 uses weighted counts within
    /// each class, then averages equally over all 2–256 classes, including
    /// zero for a class with no true or predicted weight.
    pub fn classification(classes: usize) -> Result<Self> {
        ensure!((2..=256).contains(&classes), "expected 2..256 classes");
        Ok(Self::new(Outcome::Classes {
            counts: (0..classes).map(|_| Class::default()).collect(),
            input: None,
            loss: Sum::default(),
            correct: Sum::default(),
        }))
    }

    fn check(&self, weight: f64) -> Result<()> {
        ensure!(self.rows < u64::MAX, "too many observations");
        ensure!(
            weight == 0. || (1e-6..=1e6).contains(&weight),
            "expected weight 0 or [1e-6, 1e6]"
        );
        Ok(())
    }

    fn record(&mut self, w: f64) {
        self.rows += 1;
        if w > 0. {
            self.positive += 1;
            self.min = self.min.min(w);
            self.max = self.max.max(w);
            self.mass.add(w);
            self.squares.add(w * w);
        }
    }

    /// Add a finite scalar prediction and target. Poisson needs a positive
    /// rate and an integer count in `0..=16_777_216`. Returns an error if
    /// the weighted totals exceed the range of `f64`.
    pub fn push(&mut self, actual: f64, prediction: f64, weight: f64) -> Result<()> {
        self.check(weight)?;
        let Outcome::Number(stats) = &mut self.outcome else {
            bail!("a classifier requires logits or probabilities");
        };
        stats.push(actual, prediction, weight, self.mass.value)?;
        self.record(weight);
        Ok(())
    }

    /// Add one finite logit for binary class 1, or one per multiclass
    /// label. Log loss is computed in logit space, without clipping.
    pub fn push_logits(&mut self, actual: usize, logits: &[f32], weight: f64) -> Result<()> {
        self.class(actual, weight, Input::Logits, |n| {
            validate_logits(n, logits)?;
            let (best, _, loss) = class_loss(actual, logits, 1., |_| {});
            Ok((best, loss))
        })
    }

    /// Add probabilities in class-ID order, including both binary classes.
    /// Use either probabilities or logits throughout the stream. Ties prefer
    /// the smallest ID. Probabilities must sum to one within `1e-6`; only
    /// log loss floors the true-class probability at `1e-15`.
    pub fn push_probabilities(
        &mut self,
        actual: usize,
        probabilities: &[f64],
        weight: f64,
    ) -> Result<()> {
        self.class(actual, weight, Input::Probabilities, |n| {
            validate_probabilities(n, probabilities)?;
            Ok((
                best_class(probabilities),
                -probabilities[actual].max(1e-15).ln(),
            ))
        })
    }

    fn class(
        &mut self,
        actual: usize,
        weight: f64,
        source: Input,
        score: impl FnOnce(usize) -> Result<(usize, f64)>,
    ) -> Result<()> {
        self.check(weight)?;
        let Outcome::Classes {
            counts,
            input,
            loss,
            correct,
        } = &mut self.outcome
        else {
            bail!("class predictions require a classifier");
        };
        ensure!(actual < counts.len(), "class ID out of bounds");
        ensure!(
            input.is_none_or(|previous| previous == source),
            "cannot mix logits and probabilities"
        );
        let (best, error) = score(counts.len())?;
        *input = Some(source);
        if weight > 0. {
            counts[actual].actual.add(weight);
            counts[best].predicted.add(weight);
            if actual == best {
                correct.add(weight);
                counts[actual].hits.add(weight);
            }
            loss.add(weight * error);
        }
        self.record(weight);
        Ok(())
    }

    /// Finalize once after all batches. At least one weight must be positive.
    pub fn finish(self) -> Result<WeightedReport> {
        ensure!(
            self.positive > 0,
            "evaluation needs at least one positive weight"
        );
        let mass = self.mass.value;
        let metrics = match self.outcome {
            Outcome::Number(values) => values.finish(self.rows, mass),
            Outcome::Classes {
                counts,
                loss,
                correct,
                ..
            } => Metrics::Classification {
                rows: self.rows,
                log_loss: loss.value / mass,
                accuracy: correct.value / mass,
                macro_f1: counts.iter().map(Class::f1).sum::<f64>() / counts.len() as f64,
            },
        };
        ensure!(metrics.valid_values(), "non-finite weighted evaluation");
        Ok(WeightedReport {
            metrics,
            positive_rows: self.positive,
            zero_rows: self.rows - self.positive,
            weight_sum: mass,
            min_positive: self.min,
            max_weight: self.max,
            effective_rows: (mass * mass / self.squares.value).clamp(1., self.positive as f64),
        })
    }

    pub(super) fn for_schema(schema: &crate::Schema) -> Result<Self> {
        match schema.task {
            Task::Regression => Ok(Self::regression()),
            Task::Poisson => Ok(Self::poisson()),
            Task::Quantile => Self::quantile(schema.quantile.expect("validated quantile")),
            Task::Binary | Task::Multiclass => Self::classification(schema.classes.unwrap_or(2)),
            Task::Ranking => bail!("weight_column is unsupported for ranking"),
        }
    }

    pub(super) fn add_batch(
        &mut self,
        profile: &Profile,
        batch: &data::Batch,
        weights: &[f64],
        outputs: &[f32],
    ) -> Result<()> {
        let schema = &profile.schema;
        let width = schema.outputs();
        ensure!(
            weights.len() == batch.y.len() && outputs.len() == weights.len() * width,
            "misaligned weighted evaluation batch"
        );
        for (i, ((&y, &w), logits)) in batch
            .y
            .iter()
            .zip(weights)
            .zip(outputs.chunks_exact(width))
            .enumerate()
        {
            if schema.task.is_classification() {
                self.push_logits(y as usize, logits, w)?;
            } else {
                let value = super::scalar(schema.task, profile.target, logits[0]);
                self.push(
                    batch.actual(i),
                    schema.restore_output(value, batch.initial(i))?,
                    w,
                )?;
            }
        }
        Ok(())
    }
}

pub(crate) fn evaluate_weighted(
    net: &Network,
    profile: &Profile,
    input: &Path,
    column: &str,
    size: usize,
) -> Result<WeightedReport> {
    profile.schema.validate_weight_column(column)?;
    let mut scores = WeightedScores::for_schema(&profile.schema)?;
    data::column_batches(
        input,
        profile,
        size,
        ("weight", column),
        false,
        |row, text| data::parse_weight(text.trim(), row, column),
        |batch, weights| {
            #[cfg(not(feature = "torch"))]
            if profile.model.shared_members > 1 {
                use super::Prediction;
                let inputs = crate::model::row::Inputs::Dense(&batch.x);
                let means = crate::predict::shared::predictions(net, profile, inputs, None)?;
                for (i, ((&actual, &w), mean)) in batch.y.iter().zip(weights).zip(means).enumerate()
                {
                    match mean {
                        Prediction::Regression { prediction } => scores.push(
                            batch.actual(i),
                            profile
                                .schema
                                .restore_output(prediction, batch.initial(i))?,
                            w,
                        )?,
                        Prediction::Classification { probabilities, .. } => {
                            scores.push_probabilities(actual as usize, &probabilities, w)?;
                        }
                        Prediction::Ranking { .. } => unreachable!("shared ranking is unsupported"),
                    }
                }
                return Ok(());
            }
            scores.add_batch(profile, batch, weights, &net.logits(batch)?)
        },
    )?;
    scores.finish()
}
