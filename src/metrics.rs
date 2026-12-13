//! Streaming metrics in original target units. Lower selection scores are better.
use crate::{
    config::Task,
    data::{self, Profile},
    model::Network,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Metrics {
    Regression {
        rows: u64,
        rmse: f64,
        mae: f64,
        r2: Option<f64>,
    },
    Classification {
        rows: u64,
        log_loss: f64,
        accuracy: f64,
        macro_f1: f64,
    },
}

impl Metrics {
    pub fn score(&self) -> f64 {
        match *self {
            Self::Regression { rmse, .. } => rmse,
            Self::Classification { log_loss, .. } => log_loss,
        }
    }

    pub fn rows(&self) -> u64 {
        match *self {
            Self::Regression { rows, .. } | Self::Classification { rows, .. } => rows,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Prediction {
    Regression {
        prediction: f64,
    },
    Classification {
        prediction: usize,
        probabilities: Vec<f64>,
    },
}

/// Binary logits use the equivalent two-class scores [0, logit].
fn class_stats(logits: &[f32], mut weight: impl FnMut(f64)) -> (usize, f64, f64) {
    let binary;
    let scores = if logits.len() == 1 {
        binary = [0., logits[0]];
        &binary[..]
    } else {
        logits
    };
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    let max = f64::from(scores[best]);
    let mut sum = 0.;
    for &x in scores {
        let w = (f64::from(x) - max).exp();
        weight(w);
        sum += w;
    }
    (best, max, sum)
}

fn softmax(logits: &[f32]) -> (Vec<f64>, usize) {
    let mut p = Vec::with_capacity(logits.len().max(2));
    let (best, _, sum) = class_stats(logits, |w| p.push(w));
    for value in &mut p {
        *value /= sum;
    }
    (p, best)
}

pub(crate) fn decode(profile: &Profile, logits: &[f32]) -> Prediction {
    match profile.schema.task {
        Task::Regression => Prediction::Regression {
            prediction: profile.target.restore(logits[0]),
        },
        _ => {
            let (probabilities, prediction) = softmax(logits);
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

#[derive(Default)]
struct Reducer {
    rows: u64,
    loss: f64,
    absolute: f64,
    mean: f64,
    m2: f64,
    classes: Vec<Class>,
}

impl Reducer {
    fn add_regression(&mut self, actual: f64, prediction: f64) {
        self.rows += 1;
        let err = prediction - actual;
        self.loss += err * err;
        self.absolute += err.abs();
        let delta = actual - self.mean;
        self.mean += delta / self.rows as f64;
        self.m2 += delta * (actual - self.mean);
    }

    fn add_class(&mut self, actual: usize, logits: &[f32]) {
        self.rows += 1;
        let (best, max, sum) = class_stats(logits, |_| {});
        let score = if logits.len() == 1 {
            if actual == 0 {
                0.
            } else {
                f64::from(logits[0])
            }
        } else {
            f64::from(logits[actual])
        };
        self.loss += (max - score) + sum.ln();
        self.classes[actual].actual += 1;
        self.classes[best].predicted += 1;
        self.classes[actual].hits += u64::from(best == actual);
    }

    fn finish(&self) -> Result<Metrics> {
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
            let f1: f64 = self
                .classes
                .iter()
                .map(|c| 2. * c.hits as f64 / (c.actual + c.predicted).max(1) as f64)
                .sum();
            Ok(Metrics::Classification {
                rows,
                log_loss: self.loss / count,
                accuracy: hits as f64 / count,
                macro_f1: f1 / self.classes.len() as f64,
            })
        }
    }
}

pub(crate) fn evaluate(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
) -> Result<Metrics> {
    let mut stats = Reducer::default();
    if profile.schema.task != Task::Regression {
        stats
            .classes
            .resize_with(profile.schema.classes.unwrap_or(2), Class::default);
    }
    data::batches(path, profile, true, size, |batch| {
        let outputs = net.logits(batch)?;
        for (&y, logits) in batch
            .y
            .iter()
            .zip(outputs.chunks_exact(profile.schema.outputs()))
        {
            if profile.schema.task == Task::Regression {
                stats.add_regression(f64::from(y), profile.target.restore(logits[0]));
            } else {
                stats.add_class(y as usize, logits);
            }
        }
        Ok(())
    })?;
    stats.finish()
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
    fn extreme_logits_and_ties_are_well_defined() -> Result<()> {
        let mut r = Reducer::default();
        r.classes.resize_with(2, Class::default);
        r.add_class(0, &[1000.]);
        r.add_class(1, &[1000.]);
        assert_eq!(
            r.finish()?,
            Metrics::Classification {
                rows: 2,
                accuracy: 0.5,
                log_loss: 500.,
                macro_f1: 1. / 3.
            }
        );
        let (p, k) = softmax(&[0., 0., 0.]);
        assert_eq!(p, vec![1. / 3.; 3]);
        assert_eq!(k, 0);
        Ok(())
    }

    #[test]
    fn binary_probabilities_match_two_class_softmax() {
        for logit in [-1000., -0.5, 0., 0.5, 1000.] {
            let (p, label) = softmax(&[logit]);
            assert_eq!(label, usize::from(logit > 0.));
            assert!((p[0] + p[1] - 1.).abs() < 1e-15);
            assert_eq!((p, label), softmax(&[0., logit]));
        }
    }
}
