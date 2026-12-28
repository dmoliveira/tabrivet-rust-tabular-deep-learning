//! CPU reference objective for positive and unlabeled population samples.
//! Positive examples must represent the conditional positive distribution.
//! Population rows must represent the whole mixture at the supplied prior.
//! A collection selected for missing labels need not satisfy this assumption.
//! This implements the clipped empirical risk, without a corrective update.
//!
//! ```
//! use tabrivet::pu::{Sums, Source::*};
//! let mut positives = Sums::default();
//! positives.push(2., Positive)?;
//! let mut population = Sums::default();
//! population.push(-1., Population)?;
//! positives.merge(population)?;
//! let batch = positives.finish(0.5)?;
//! assert!(batch.clipped);
//! assert_eq!(batch.gradient(-1., Population)?, 0.);
//! # Ok::<(), anyhow::Error>(())
//! ```
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Source {
    Positive,
    /// Representative population draw, including unobserved positives.
    Population,
}

/// Unnormalized worker statistics. Either sample can be absent on a worker.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sums {
    p: u64,
    u: u64,
    positive_loss: f64,
    positive_as_negative: f64,
    population_as_negative: f64,
}

impl Sums {
    pub fn push(&mut self, logit: f64, source: Source) -> Result<()> {
        ensure!(logit.is_finite(), "expected a finite logit");
        let tail = (-logit.abs()).exp().ln_1p();
        let negative = logit.max(0.) + tail;
        let row = match source {
            Source::Positive => Self {
                p: 1,
                positive_loss: (-logit).max(0.) + tail,
                positive_as_negative: negative,
                ..Self::default()
            },
            Source::Population => Self {
                u: 1,
                population_as_negative: negative,
                ..Self::default()
            },
        };
        self.merge(row)
    }

    /// Pool before calling `finish`. Use a fixed reduction order for replay.
    pub fn merge(&mut self, other: Self) -> Result<()> {
        let count = |a: u64, b| {
            a.checked_add(b)
                .ok_or_else(|| anyhow::anyhow!("sample count overflow"))
        };
        let next = Self {
            p: count(self.p, other.p)?,
            u: count(self.u, other.u)?,
            positive_loss: self.positive_loss + other.positive_loss,
            positive_as_negative: self.positive_as_negative + other.positive_as_negative,
            population_as_negative: self.population_as_negative + other.population_as_negative,
        };
        ensure!(
            next.positive_loss.is_finite()
                && next.positive_as_negative.is_finite()
                && next.population_as_negative.is_finite(),
            "loss sum overflow"
        );
        *self = next;
        Ok(())
    }

    /// Decide the branch once for a logical batch. The prior is the positive
    /// proportion in the population, independent of the two sample sizes.
    pub fn finish(self, prior: f64) -> Result<Risk> {
        ensure!(
            prior > 0. && prior < 1.,
            "positive prior must be strictly between 0 and 1"
        );
        ensure!(
            self.p > 0 && self.u > 0,
            "need both positive and population samples"
        );
        let positive = prior / self.p as f64;
        let population = 1. / self.u as f64;
        let correction = self.population_as_negative / self.u as f64
            - prior * (self.positive_as_negative / self.p as f64);
        let loss = prior * (self.positive_loss / self.p as f64) + correction.max(0.);
        ensure!(loss.is_finite(), "risk overflow");
        Ok(Risk {
            positives: self.p,
            population: self.u,
            correction,
            loss,
            clipped: correction < 0.,
            positive_factor: positive,
            population_factor: if correction > 0. { population } else { 0. },
        })
    }
}

/// Broadcast this result to every shard of the same minibatch.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Risk {
    pub positives: u64,
    pub population: u64,
    /// Unclipped negative contribution B.
    pub correction: f64,
    /// Prior-weighted positive loss plus max(0, B).
    pub loss: f64,
    /// True exactly when B was negative.
    pub clipped: bool,
    #[serde(skip)]
    positive_factor: f64,
    #[serde(skip)]
    population_factor: f64,
}

impl Risk {
    /// Derivative with respect to an original logit. At B = 0 the chosen
    /// subgradient of max(0, B) is zero. No further shard averaging is needed.
    pub fn gradient(&self, logit: f64, source: Source) -> Result<f64> {
        ensure!(logit.is_finite(), "expected a finite logit");
        let sigmoid = |x: f64| {
            let e = (-x.abs()).exp();
            if x < 0. { e / (1. + e) } else { 1. / (1. + e) }
        };
        Ok(match source {
            // softplus(-z) - softplus(z) = -z when both terms are active.
            Source::Positive if self.population_factor > 0. => -self.positive_factor,
            Source::Positive => -self.positive_factor * sigmoid(-logit),
            Source::Population => self.population_factor * sigmoid(logit),
        })
    }
}
