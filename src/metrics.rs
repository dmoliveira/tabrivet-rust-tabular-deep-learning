//! Streaming metrics in original target units. Lower selection scores are better.
mod curves;
#[cfg(feature = "train")]
pub(crate) mod folds;
mod permutation;
mod reliability;
mod report;
mod review;
mod review_plot;
mod weighted;
use crate::{
    config::Task,
    data::{self, Profile},
    model::Network,
};
use anyhow::{Result, ensure};
pub(crate) use curves::Scores;
pub use permutation::{
    GroupedPermutationImportance, PermutationEffect, PermutationGroupEffect, PermutationImportance,
    PermutationOptions,
};
pub(crate) use permutation::{grouped_permutation_importance, permutation_importance};
pub(crate) use report::classification_report;
pub use report::{
    ClassCurve, ClassMetrics, ClassificationGroup, ClassificationOptions, ClassificationReport,
    ClassificationScores, ConfidenceBin, CurveMean, GroupedClassificationReport,
    GroupedClassificationScores, OneVsRest, PositiveBin, PositiveReliability, TopKAccuracy,
};
pub use review::{ReviewAtPercent, ReviewReport, ReviewTie};
use serde::{Deserialize, Serialize};
use std::path::Path;
pub(crate) use weighted::evaluate_weighted;
pub use weighted::{
    EqualGroupReport, GroupedRegressionReport, GroupedRegressionScores, PredictionColumns,
    PredictionCsv, PredictionCsvReport, RegressionReport, RegressionScores, WeightedBinaryReport,
    WeightedBinaryScores, WeightedReport, WeightedScores,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Metrics {
    Regression {
        rows: u64,
        rmse: f64,
        mae: f64,
        r2: Option<f64>,
    },
    Poisson {
        rows: u64,
        mean_deviance: f64,
        rmse: f64,
        mae: f64,
    },
    Quantile {
        rows: u64,
        quantile: f64,
        pinball: f64,
        coverage: f64,
    },
    Ranking {
        rows: u64,
        groups: u64,
        skipped_zero_gain: u64,
        ndcg_at_10: f64,
        mrr_at_10: f64,
    },
    Classification {
        rows: u64,
        log_loss: f64,
        accuracy: f64,
        macro_f1: f64,
    },
}

impl Metrics {
    pub(crate) fn validate_record(
        &self,
        schema: &crate::Schema,
        split: &data::Dataset,
    ) -> Result<()> {
        ensure!(
            self.rows() == split.rows && self.valid_values(),
            "invalid validation metric"
        );
        ensure!(
            match self {
                Self::Regression { .. } => schema.task == Task::Regression,
                Self::Poisson { .. } => schema.task == Task::Poisson,
                Self::Quantile { quantile, .. } => schema.quantile == Some(*quantile),
                Self::Classification { .. } => schema.task.is_classification(),
                Self::Ranking { groups, .. } =>
                    schema.task == Task::Ranking && Some(*groups) == split.groups,
            },
            "metrics incompatible with task"
        );
        Ok(())
    }

    /// Check every field before accepting a saved validation history.
    pub(crate) fn valid_values(&self) -> bool {
        let loss = |v: f64| v.is_finite() && v >= 0.;
        let fraction = |v| (0.0..=1.0).contains(&v);
        match *self {
            Self::Regression { rmse, mae, r2, .. } => {
                loss(rmse) && loss(mae) && r2.is_none_or(|v| v.is_finite() && v <= 1.)
            }
            Self::Poisson {
                mean_deviance,
                rmse,
                mae,
                ..
            } => loss(mean_deviance) && loss(rmse) && loss(mae),
            Self::Quantile {
                pinball, coverage, ..
            } => loss(pinball) && fraction(coverage),
            Self::Ranking {
                rows,
                groups,
                skipped_zero_gain,
                ndcg_at_10,
                mrr_at_10,
            } => {
                skipped_zero_gain < groups
                    && groups <= rows
                    && fraction(ndcg_at_10)
                    && fraction(mrr_at_10)
            }
            Self::Classification {
                log_loss,
                accuracy,
                macro_f1,
                ..
            } => loss(log_loss) && fraction(accuracy) && fraction(macro_f1),
        }
    }

    /// Default task loss: RMSE in the reported units, mean Poisson deviance,
    /// pinball loss, `1 - NDCG@10` or log loss. Binary ROC selection instead
    /// minimizes `1 - roc_auc`, leaving the reported log loss intact.
    pub fn score(&self) -> f64 {
        match *self {
            Self::Regression { rmse, .. } => rmse,
            Self::Poisson { mean_deviance, .. } => mean_deviance,
            Self::Quantile { pinball, .. } => pinball,
            Self::Ranking { ndcg_at_10, .. } => 1. - ndcg_at_10,
            Self::Classification { log_loss, .. } => log_loss,
        }
    }

    pub fn rows(&self) -> u64 {
        match *self {
            Self::Regression { rows, .. }
            | Self::Poisson { rows, .. }
            | Self::Quantile { rows, .. }
            | Self::Ranking { rows, .. }
            | Self::Classification { rows, .. } => rows,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Prediction {
    Ranking {
        score: f64,
    },
    Regression {
        prediction: f64,
    },
    Classification {
        prediction: usize,
        probabilities: Vec<f64>,
    },
}

/// Binary logits use the equivalent two-class scores [0, logit].
pub(crate) fn class_logits<'a>(logits: &'a [f32], binary: &'a mut [f32; 2]) -> &'a [f32] {
    if let [z] = logits {
        *binary = [0., *z];
        binary
    } else {
        logits
    }
}

/// Compare in the original score space: logits for one network or mean
/// probabilities when combining several predictions.
pub(crate) fn class_order<T: PartialOrd>(scores: &[T], a: usize, b: usize) -> std::cmp::Ordering {
    scores[b]
        .partial_cmp(&scores[a])
        .expect("finite class score")
        .then(a.cmp(&b))
}

/// Zero-based position in the same order as `Predictor::top_classes`.
/// The winner needs no second scan. See proofs/Shortlist.lean.
pub(crate) fn class_rank<T: PartialOrd>(scores: &[T], best: usize, actual: usize) -> usize {
    if actual == best {
        return 0;
    }
    if scores.len() <= 2 {
        // Whether supplied as [logit] or [p0, p1], a miss ranks second.
        return 1;
    }
    (0..scores.len())
        .filter(|&i| class_order(scores, i, actual).is_lt())
        .count()
}

/// First maximum in a nonempty slice of finite class scores.
pub(crate) fn best_class<T: PartialOrd>(scores: &[T]) -> usize {
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    best
}

// Keep ranks and the maximum in the original score space. Only scale the
// differences, in float64, including for finite scores near ±f32::MAX.
pub(crate) fn class_stats(
    logits: &[f32],
    inverse_temperature: f64,
    weight: impl FnMut(f64),
) -> (usize, f64, f64) {
    let (best, max, sum, _) = class_weights(logits, inverse_temperature, weight);
    (best, max, sum)
}

// Keep the original summation order for probabilities. The separate tail
// retains tiny contributions even when adding them to the winner rounds to 1.
pub(crate) fn class_weights(
    logits: &[f32],
    inverse_temperature: f64,
    mut weight: impl FnMut(f64),
) -> (usize, f64, f64, f64) {
    if let &[z] = logits {
        // The winning exponential is exactly one. Compute only the other
        // term and emit both in the same [0, z] order as a full softmax.
        let z = f64::from(z);
        let other = (-z.abs() * inverse_temperature).exp();
        if z > 0. {
            weight(other);
            weight(1.);
            return (1, z, other + 1., other);
        }
        weight(1.);
        weight(other);
        return (0, 0., 1. + other, other);
    }
    let best = best_class(logits);
    let max = f64::from(logits[best]);
    let mut sum = 0.;
    let mut tail = 0.;
    for (i, &x) in logits.iter().enumerate() {
        let w = if i == best {
            1.
        } else {
            let w = ((f64::from(x) - max) * inverse_temperature).exp();
            tail += w;
            w
        };
        weight(w);
        sum += w;
    }
    (best, max, sum, tail)
}

fn class_loss(
    actual: usize,
    logits: &[f32],
    inverse_temperature: f64,
    weight: impl FnMut(f64),
) -> (usize, f64, f64) {
    let (best, max, sum, tail) = class_weights(logits, inverse_temperature, weight);
    let score = f64::from(class_logits(logits, &mut [0.; 2])[actual]);
    (
        best,
        sum,
        (max - score) * inverse_temperature + tail.ln_1p(),
    )
}

fn softmax(logits: &[f32], inverse_temperature: f64) -> (Vec<f64>, usize) {
    let mut p = Vec::with_capacity(logits.len().max(2));
    let best = softmax_into(logits, inverse_temperature, &mut p);
    (p, best)
}

pub(crate) fn softmax_into(logits: &[f32], inverse_temperature: f64, p: &mut Vec<f64>) -> usize {
    p.clear();
    let (best, _, sum) = class_stats(logits, inverse_temperature, |w| p.push(w));
    for value in p {
        *value /= sum;
    }
    best
}

pub(crate) fn scalar(task: Task, target: data::Scale, value: f32) -> f64 {
    match task {
        Task::Regression | Task::Quantile => target.restore(value),
        Task::Poisson => crate::model::poisson_rate(value),
        Task::Ranking => f64::from(value),
        Task::Binary | Task::Multiclass => unreachable!("expected scalar prediction"),
    }
}

pub(crate) fn decode(profile: &Profile, logits: &[f32]) -> Prediction {
    decode_at(profile, logits, 1.)
}

pub(crate) fn decode_at(profile: &Profile, logits: &[f32], inverse_temperature: f64) -> Prediction {
    match profile.schema.task {
        Task::Regression | Task::Quantile | Task::Poisson => Prediction::Regression {
            prediction: scalar(profile.schema.task, profile.target, logits[0]),
        },
        Task::Ranking => Prediction::Ranking {
            score: logits[0].into(),
        },
        Task::Binary | Task::Multiclass => {
            let (probabilities, prediction) = softmax(logits, inverse_temperature);
            Prediction::Classification {
                prediction,
                probabilities,
            }
        }
    }
}

#[derive(Default)]
struct Class {
    actual: u64,
    predicted: u64,
    hits: u64,
}

impl Class {
    fn f1(&self) -> f64 {
        2. * self.hits as f64 / (self.actual as f64 + self.predicted as f64).max(1.)
    }
}

#[derive(Default)]
pub(crate) struct Reducer {
    rows: u64,
    loss: f64,
    absolute: f64,
    mean: f64,
    m2: f64,
    classes: Vec<Class>,
}

impl Reducer {
    pub(crate) fn classifier(classes: usize) -> Self {
        Self {
            classes: (0..classes).map(|_| Class::default()).collect(),
            ..Default::default()
        }
    }

    /// Already decoded means have no single set of logits. Keep the f64
    /// probabilities and use the exported-score floor only for log loss.
    #[cfg(not(feature = "torch"))]
    pub(crate) fn add_mean(&mut self, actual: f32, mean: &Prediction) {
        match mean {
            Prediction::Regression { prediction } => {
                self.add_regression(actual.into(), *prediction)
            }
            Prediction::Classification {
                prediction,
                probabilities,
            } => self.add_probabilities(actual as usize, *prediction, probabilities),
            Prediction::Ranking { .. } => unreachable!("ranking uses a per-query reducer"),
        }
    }

    pub(crate) fn add_probabilities(&mut self, actual: usize, best: usize, p: &[f64]) {
        self.record_class(actual, best, -p[actual].max(1e-15).ln());
    }

    pub(crate) fn add_regression(&mut self, actual: f64, prediction: f64) {
        self.rows += 1;
        let err = prediction - actual;
        self.loss += err * err;
        self.absolute += err.abs();
        let delta = actual - self.mean;
        self.mean += delta / self.rows as f64;
        self.m2 += delta * (actual - self.mean);
    }

    pub(crate) fn add_class(
        &mut self,
        actual: usize,
        logits: &[f32],
        inverse_temperature: f64,
        weight: impl FnMut(f64),
    ) -> (usize, f64) {
        let (best, sum, loss) = class_loss(actual, logits, inverse_temperature, weight);
        self.record_class(actual, best, loss);
        (best, sum)
    }

    fn record_class(&mut self, actual: usize, best: usize, loss: f64) {
        self.rows += 1;
        self.loss += loss;
        self.classes[actual].actual += 1;
        self.classes[best].predicted += 1;
        self.classes[actual].hits += u64::from(best == actual);
    }

    pub(crate) fn finish(&self) -> Result<Metrics> {
        ensure!(
            self.rows > 0 && self.loss.is_finite(),
            "empty or non-finite evaluation"
        );
        let count = self.rows as f64;
        let rows = self.rows;
        if self.classes.is_empty() {
            Ok(Metrics::Regression {
                rows,
                rmse: (self.loss / count).sqrt(),
                mae: self.absolute / count,
                r2: (self.m2 > 0.).then(|| 1. - self.loss / self.m2),
            })
        } else {
            let hits: u64 = self.classes.iter().map(|c| c.hits).sum();
            let f1: f64 = self.classes.iter().map(Class::f1).sum();
            Ok(Metrics::Classification {
                rows,
                log_loss: self.loss / count,
                accuracy: hits as f64 / count,
                macro_f1: f1 / self.classes.len() as f64,
            })
        }
    }
}

/// Twice the log-likelihood gap to a model that predicts each count
/// exactly. Preserve precision near the minimum without taking log1p(-1)
/// for counts much larger than the predicted rate.
pub(crate) fn deviance(y: f64, rate: f64) -> f64 {
    if y == 0. {
        return 2. * rate;
    }
    let d = (rate - y) / y;
    let log_ratio = if d.abs() < 0.5 {
        d.ln_1p()
    } else if rate / y < f64::MIN_POSITIVE {
        // External positive rates can be subnormal even before dividing.
        rate.ln() - y.ln()
    } else {
        (rate / y).ln()
    };
    2. * y * (d - log_ratio).max(0.)
}

enum Accumulator {
    Standard(Reducer),
    Poisson {
        rows: u64,
        deviance: f64,
        squared: f64,
        absolute: f64,
    },
    Quantile {
        quantile: f64,
        rows: u64,
        loss: f64,
        covered: u64,
    },
    Ranking(crate::ranking::RankMetrics),
}

impl Accumulator {
    fn new(profile: &Profile) -> Result<Self> {
        Self::for_schema(&profile.schema)
    }

    fn for_schema(schema: &crate::Schema) -> Result<Self> {
        if schema.task == Task::Ranking {
            return Ok(Self::Ranking(crate::ranking::RankMetrics::new()?));
        }
        if schema.task == Task::Poisson {
            return Ok(Self::Poisson {
                rows: 0,
                deviance: 0.,
                squared: 0.,
                absolute: 0.,
            });
        }
        if let Some(quantile) = schema.quantile {
            return Ok(Self::Quantile {
                quantile,
                rows: 0,
                loss: 0.,
                covered: 0,
            });
        }
        let stats = if schema.task.is_classification() {
            Reducer::classifier(schema.classes.unwrap_or(2))
        } else {
            Reducer::default()
        };
        Ok(Self::Standard(stats))
    }

    // Use the same reduction for validation and every importance perturbation.
    fn score_rows(
        &mut self,
        net: &Network,
        profile: &Profile,
        x: &[f32],
        labels: &[f32],
        groups: &[bool],
        offsets: &[data::Offset],
    ) -> Result<()> {
        #[cfg(not(feature = "torch"))]
        if profile.model.shared_members > 1 {
            let Self::Standard(stats) = self else {
                unreachable!("shared members require point regression or classification")
            };
            let inputs = crate::model::row::Inputs::Dense(x);
            let means = crate::predict::shared::predictions(net, profile, inputs, None)?;
            for (i, (&actual, mean)) in labels.iter().zip(means).enumerate() {
                let offset = offsets.get(i);
                let value = profile.output(mean, offset.map(|o| o.initial))?;
                if let (Some(o), Prediction::Regression { prediction }) = (offset, &value) {
                    stats.add_regression(o.actual, *prediction);
                } else {
                    stats.add_mean(actual, &value);
                }
            }
            return Ok(());
        }
        self.add_rows(
            profile,
            labels,
            groups,
            offsets,
            &net.score(x, labels.len())?,
        )
    }

    fn add_rows(
        &mut self,
        profile: &Profile,
        labels: &[f32],
        groups: &[bool],
        offsets: &[data::Offset],
        outputs: &[f32],
    ) -> Result<()> {
        match self {
            Self::Poisson {
                rows,
                deviance: total,
                squared,
                absolute,
            } => {
                *rows += labels.len() as u64;
                for (&actual, &logit) in labels.iter().zip(outputs) {
                    let rate = crate::model::poisson_rate(logit);
                    let y = f64::from(actual);
                    *total += deviance(y, rate);
                    *squared += (rate - y).powi(2);
                    *absolute += (rate - y).abs();
                }
            }
            Self::Ranking(stats) => {
                for ((&new, &y), &score) in groups.iter().zip(labels).zip(outputs) {
                    stats.add(new, y, score)?;
                }
            }
            Self::Quantile {
                quantile,
                rows,
                loss,
                covered,
            } => {
                *rows += labels.len() as u64;
                for (&y, &score) in labels.iter().zip(outputs) {
                    let err = f64::from(y) - profile.target.restore(score);
                    *covered += u64::from(err <= 0.);
                    *loss += (*quantile * err).max((*quantile - 1.) * err);
                }
            }
            Self::Standard(stats) => {
                for (i, (&y, logits)) in labels
                    .iter()
                    .zip(outputs.chunks_exact(profile.schema.outputs()))
                    .enumerate()
                {
                    if profile.schema.task == Task::Regression {
                        let offset = offsets.get(i);
                        stats.add_regression(
                            offset.map_or(f64::from(y), |o| o.actual),
                            profile.schema.restore_output(
                                profile.target.restore(logits[0]),
                                offset.map(|o| o.initial),
                            )?,
                        );
                    } else {
                        stats.add_class(y as usize, logits, 1., |_| {});
                    }
                }
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<Metrics> {
        match self {
            Self::Standard(stats) => stats.finish(),
            Self::Ranking(stats) => stats.finish(),
            Self::Poisson {
                rows,
                deviance,
                squared,
                absolute,
            } => {
                ensure!(
                    rows > 0 && deviance.is_finite() && squared.is_finite() && absolute.is_finite(),
                    "empty or non-finite count evaluation"
                );
                let n = rows as f64;
                Ok(Metrics::Poisson {
                    rows,
                    mean_deviance: deviance / n,
                    rmse: (squared / n).sqrt(),
                    mae: absolute / n,
                })
            }
            Self::Quantile {
                quantile,
                rows,
                loss,
                covered,
            } => {
                ensure!(
                    rows > 0 && loss.is_finite(),
                    "empty or non-finite quantile evaluation"
                );
                Ok(Metrics::Quantile {
                    rows,
                    quantile,
                    pinball: loss / rows as f64,
                    coverage: covered as f64 / rows as f64,
                })
            }
        }
    }
}

/// Use exactly the labels and unscaled units of an externally transformed
/// recipe for checkpoint selection. Public evaluation scores served amounts.
#[cfg(feature = "train")]
pub(crate) fn validation(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
) -> Result<Metrics> {
    let transform = profile.schema.target_transform;
    if transform == crate::TargetTransform::Identity {
        return evaluate(net, profile, path, size);
    }
    let mut units = profile.clone();
    units.schema.target_transform = crate::TargetTransform::Identity;
    let mut stats = Accumulator::new(profile)?;
    let mut labels = Vec::new();
    data::batches(path, profile, true, size, |batch| {
        labels.clear();
        labels.extend(batch.y.iter().map(|&y| transform.forward(y)));
        stats.score_rows(net, &units, &batch.x, &labels, &batch.new_group, &[])
    })?;
    stats.finish()
}

pub(crate) fn evaluate(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
) -> Result<Metrics> {
    let mut stats = Accumulator::new(profile)?;
    data::batches(path, profile, true, size, |batch| {
        stats.score_rows(
            net,
            profile,
            &batch.x,
            &batch.y,
            &batch.new_group,
            &batch.offsets,
        )
    })?;
    stats.finish()
}

/// Validation sensitivity to removing one feature at a time.
#[derive(Debug, Serialize)]
pub struct Importance {
    pub baseline: Metrics,
    /// Sorted by decreasing change in the public evaluation loss.
    pub features: Vec<Effect>,
}

#[derive(Debug, Serialize)]
pub struct Effect {
    pub feature: String,
    /// Positive when masking this input made the score worse.
    pub loss_increase: f64,
}

/// A logical feature can occupy several encoded inputs. Never perturb a
/// numeric measurement separately from its missing flag or split a one-hot.
#[derive(Clone, Copy)]
enum Channels {
    Number {
        start: usize,
        end: usize,
        missing: usize,
    },
    Category {
        start: usize,
        end: usize,
    },
}

impl Channels {
    /// Compare the entire encoded feature, including the missing bit. The
    /// categorical spans contain only 0 and 1, even for rare or unseen levels.
    fn same(self, a: &[f32], b: &[f32]) -> bool {
        match self {
            Self::Number {
                start,
                end,
                missing,
            } => a[missing] == b[missing] && (start..end).all(|j| a[j].to_bits() == b[j].to_bits()),
            Self::Category { start, end } => a[start..end] == b[start..end],
        }
    }

    fn replace(self, dest: &mut [f32], source: &[f32]) {
        match self {
            Self::Number {
                start,
                end,
                missing,
            } => {
                dest[start..end].copy_from_slice(&source[start..end]);
                dest[missing] = source[missing];
            }
            Self::Category { start, end } => dest[start..end].copy_from_slice(&source[start..end]),
        }
    }
}

fn channels(profile: &Profile) -> impl Iterator<Item = (&str, Channels)> {
    let numbers = profile.numeric_inputs().map(|input| {
        (
            input.name,
            Channels::Number {
                start: input.values.start,
                end: input.values.end,
                missing: input.missing,
            },
        )
    });
    let mut end = profile.numeric_width();
    let categories = profile
        .schema
        .categorical
        .iter()
        .zip(&profile.vocabularies)
        .map(move |(name, vocab)| {
            let start = end;
            end += vocab.width;
            (name.as_str(), Channels::Category { start, end })
        });
    numbers.chain(categories)
}

pub(crate) fn importance(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
) -> Result<Importance> {
    let mut baseline = Accumulator::new(profile)?;
    let width = profile.inputs();
    let mut effects = channels(profile)
        .map(|(name, cols)| Ok((name, cols, Accumulator::new(profile)?)))
        .collect::<Result<Vec<_>>>()?;
    let mut masked = vec![];
    let zeros = vec![0.; width];
    // One disk pass, one reusable extra input batch. Mask all channels of a
    // feature together, preserving the order and boundaries of ranking groups.
    data::batches(path, profile, true, size, |batch| {
        baseline.score_rows(
            net,
            profile,
            &batch.x,
            &batch.y,
            &batch.new_group,
            &batch.offsets,
        )?;
        masked.clone_from(&batch.x);
        for (_, cols, stats) in &mut effects {
            for row in masked.chunks_exact_mut(width) {
                cols.replace(row, &zeros);
            }
            stats.score_rows(
                net,
                profile,
                &masked,
                &batch.y,
                &batch.new_group,
                &batch.offsets,
            )?;
            for (row, original) in masked
                .chunks_exact_mut(width)
                .zip(batch.x.chunks_exact(width))
            {
                cols.replace(row, original);
            }
        }
        Ok(())
    })?;
    let baseline = baseline.finish()?;
    let mut features = effects
        .into_iter()
        .map(|(name, _, stats)| {
            let loss_increase = stats.finish()?.score() - baseline.score();
            Ok(Effect {
                feature: name.to_owned(),
                loss_increase,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    features.sort_by(|a, b| b.loss_increase.total_cmp(&a.loss_increase));
    Ok(Importance { baseline, features })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_units_and_constant_target() -> Result<()> {
        let mut r = Reducer::default();
        r.add_regression(1., 2.);
        r.add_regression(3., 2.);
        assert_eq!(
            r.finish()?,
            Metrics::Regression {
                rows: 2,
                rmse: 1.,
                mae: 1.,
                r2: Some(0.)
            }
        );
        let mut r = Reducer::default();
        r.add_regression(1., 1.);
        assert!(matches!(r.finish()?, Metrics::Regression { r2: None, .. }));
        Ok(())
    }

    #[test]
    fn poisson_deviance_handles_zeros_near_ties_and_extreme_rates() {
        assert_eq!(deviance(0., 2.), 4.);
        assert_eq!(deviance(4., 4.), 0.);
        assert!((deviance(4., 2.) - (8. * 2_f64.ln() - 4.)).abs() < 1e-12);
        assert!((deviance(1e7, 1e7 + 1.) - 1e-7).abs() < 1e-13);
        for x in [-f32::MAX, f32::MAX] {
            let rate = crate::model::poisson_rate(x);
            let loss = deviance(16_777_216., rate);
            assert!(rate > 0. && loss.is_finite() && loss > 0.);
        }
    }

    #[test]
    fn extreme_logits_and_ties_are_well_defined() -> Result<()> {
        let mut r = Reducer::classifier(2);
        r.add_class(0, &[1000.], 1., |_| {});
        r.add_class(1, &[1000.], 1., |_| {});
        assert_eq!(
            r.finish()?,
            Metrics::Classification {
                rows: 2,
                accuracy: 0.5,
                log_loss: 500.,
                macro_f1: 1. / 3.
            }
        );
        let (p, k) = softmax(&[0., 0., 0.], 1.);
        assert_eq!(p, vec![1. / 3.; 3]);
        assert_eq!(k, 0);
        Ok(())
    }

    #[test]
    fn confident_correct_logits_keep_small_positive_losses() {
        for (logit, expected) in [(40., 4.248354255291589e-18), (50., 1.9287498479639178e-22)] {
            for (label, z) in [(0, -logit), (1, logit)] {
                let (best, _, loss) = class_loss(label, &[z], 1., |_| {});
                assert_eq!(best, label);
                assert!(loss > 0. && (loss / expected - 1.).abs() < 1e-14, "{loss}");
            }
        }
        for winner in 0..3 {
            let mut logits = [0.; 3];
            logits[winner] = 40.;
            let mut weights = Vec::new();
            let (best, sum, loss) = class_loss(winner, &logits, 1., |w| weights.push(w));
            let expected = (2. * (-40_f64).exp()).ln_1p();
            assert_eq!(best, winner);
            assert!(loss > 0. && (loss / expected - 1.).abs() < 1e-14, "{loss}");
            assert_eq!(weights[winner], 1.);
            assert_eq!(weights.iter().sum::<f64>(), sum);
            assert_eq!(
                class_loss(winner, &logits, 0.5, |_| {}).2,
                (2. * (-20_f64).exp()).ln_1p()
            );
        }
        assert_eq!(class_loss(1, &[-1000.], 1., |_| {}).2, 1000.);
        assert_eq!(class_loss(0, &[1000.], 1., |_| {}).2, 1000.);
    }

    #[test]
    fn binary_probabilities_match_two_class_softmax() {
        for logit in [-1000., -0.5, 0., 0.5, 1000.] {
            for scale in [0.25, 1., 4.] {
                let (p, label) = softmax(&[logit], scale);
                assert_eq!(label, usize::from(logit > 0.));
                assert!((p[0] + p[1] - 1.).abs() < 1e-15);
                assert_eq!((p, label), softmax(&[0., logit], scale));
            }
        }
    }
}
