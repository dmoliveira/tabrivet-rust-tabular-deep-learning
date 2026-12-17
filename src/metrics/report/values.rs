//! Keep the source precision for ordering. In particular, a shared model
//! has mean probabilities, not one set of logits to rank or calibrate.
use super::{Input, curves, validate_logits, validate_probabilities};
use crate::metrics::{best_class, class_loss, class_rank};
use anyhow::Result;

#[derive(Clone, Copy)]
pub(super) enum Values<'a> {
    Logits(&'a [f32], f64),
    Probabilities(&'a [f32]),
    // A one-member ensemble has a logit order as well as decoded scores.
    Probabilities64(&'a [f64], Option<&'a [f32]>),
    // Keep the original mean for ranking, even at saturation.
    #[cfg(not(feature = "torch"))]
    ScaledMean(&'a [f64], f64),
}

pub(super) struct Binary {
    pub best: usize,
    pub loss: f64,
    pub confidence: f64,
    pub positive: f64,
}

pub(super) struct Multiclass<'a> {
    pub best: usize,
    pub rank: usize,
    pub loss: f64,
    pub weights: &'a [f64],
    pub divisor: f64,
}

impl<'a> Values<'a> {
    pub fn input(self) -> Input {
        match self {
            Self::Logits(..) => Input::Logits,
            Self::Probabilities(_) => Input::Probabilities,
            Self::Probabilities64(..) => Input::Probabilities64,
            #[cfg(not(feature = "torch"))]
            Self::ScaledMean(..) => Input::Probabilities64,
        }
    }

    pub fn validate(self, classes: usize) -> Result<()> {
        match self {
            Self::Logits(z, _) => validate_logits(classes, z),
            Self::Probabilities(p) => validate_probabilities(classes, p),
            Self::Probabilities64(p, _) => validate_probabilities(classes, p),
            #[cfg(not(feature = "torch"))]
            Self::ScaledMean(p, _) => validate_probabilities(classes, p),
        }
    }

    // Spill before committing counts to either population.
    pub fn binary(self, actual: usize, id: u16, scores: &mut curves::Ranking) -> Result<Binary> {
        let probabilities = |p: [f64; 2], positive: bool| {
            let best = usize::from(positive);
            Binary {
                best,
                loss: -p[actual].max(1e-15).ln(),
                confidence: p[best],
                positive: p[1],
            }
        };
        Ok(match self {
            Self::Logits(z, scale) => {
                scores.push(z[0], actual, id)?;
                // The last exponential is for class 1. Subtracting p0
                // from one can erase a small but positive probability.
                let mut w1 = 0.;
                let (best, sum, loss) = class_loss(actual, z, scale, |w| w1 = w);
                Binary {
                    best,
                    loss,
                    confidence: 1. / sum,
                    positive: w1 / sum,
                }
            }
            Self::Probabilities(p) => {
                scores.push(p[1], actual, id)?;
                probabilities([p[0].into(), p[1].into()], p[1] > p[0])
            }
            Self::Probabilities64(p, logits) => {
                scores.push_probability(p[1], actual, id)?;
                probabilities([p[0], p[1]], logits.map_or(p[1] > p[0], |z| z[0] > 0.))
            }
            #[cfg(not(feature = "torch"))]
            Self::ScaledMean(p, scale) => {
                scores.push_probability(p[1], actual, id)?;
                let mut scaled = [p[0], p[1]];
                crate::predict::shared::scale_mean(&mut scaled, scale);
                probabilities(scaled, p[1] > p[0])
            }
        })
    }

    pub fn multiclass(self, actual: usize, scratch: &'a mut Vec<f64>) -> Multiclass<'a> {
        let weights = match self {
            Self::Logits(z, scale) => {
                scratch.clear();
                let (best, divisor, loss) = class_loss(actual, z, scale, |w| scratch.push(w));
                return Multiclass {
                    best,
                    rank: class_rank(z, best, actual),
                    loss,
                    weights: scratch,
                    divisor,
                };
            }
            Self::Probabilities(p) => {
                scratch.clear();
                scratch.extend(p.iter().copied().map(f64::from));
                scratch.as_slice()
            }
            Self::Probabilities64(p, _) => p,
            #[cfg(not(feature = "torch"))]
            Self::ScaledMean(p, scale) => {
                scratch.clear();
                scratch.extend_from_slice(p);
                crate::predict::shared::scale_mean(scratch, scale);
                scratch.as_slice()
            }
        };
        fn position(scores: &[impl PartialOrd], actual: usize) -> (usize, usize) {
            let best = best_class(scores);
            (best, class_rank(scores, best, actual))
        }
        let (best, rank) = match self {
            Self::Probabilities64(_, Some(z)) => position(z, actual),
            #[cfg(not(feature = "torch"))]
            Self::ScaledMean(p, _) => position(p, actual),
            _ => position(weights, actual),
        };
        Multiclass {
            best,
            rank,
            loss: -weights[actual].max(1e-15).ln(),
            weights,
            divisor: 1.,
        }
    }
}
