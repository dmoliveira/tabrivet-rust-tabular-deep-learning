use super::{Sum, WeightedReport, WeightedScores, numeric::Squares};
use anyhow::{Result, ensure};
use serde::Serialize;

/// Signed Pearson correlation and the ordinary weighted regression metrics.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegressionReport {
    #[serde(flatten)]
    pub overall: WeightedReport,
    /// Undefined when either positive-weight series is constant.
    pub pearson: Option<f64>,
}

#[derive(Clone, Copy, Default)]
struct Axis {
    origin: f64,
    mean: f64,
}

impl Axis {
    // Merge a singleton into the previous population relative to its first
    // observation. Return the deviation from the *previous* mean.
    fn update(&mut self, x: f64, mass: f64, w: f64) -> Result<f64> {
        if mass == 0. {
            self.origin = x;
            return Ok(0.);
        }
        let delta = (x - self.origin) - self.mean;
        self.mean += delta * (w / (mass + w));
        ensure!(
            delta.is_finite() && self.mean.is_finite(),
            "centered spread overflow"
        );
        Ok(delta)
    }
}

#[derive(Clone, Copy, Default)]
struct Paired {
    axes: [Axis; 2],
    spread: [Squares; 2],
    cross: Sum,
}

impl Paired {
    fn update(&mut self, x: f64, y: f64, mass: f64, w: f64) -> Result<()> {
        let dx = self.axes[0].update(x, mass, w)?;
        let dy = self.axes[1].update(y, mass, w)?;
        let weight = w * (mass / (mass + w));
        let [sx, sy] = &mut self.spread;
        let old = (sx.scale, sy.scale);
        sx.add(dx, weight);
        sy.add(dy, weight);
        if sx.scale > 0. && sy.scale > 0. {
            // Maintain covariance in units of the two independent scales.
            // Never form dx*dy, which can overflow or vanish before division.
            let factor = (old.0 / sx.scale) * (old.1 / sy.scale);
            self.cross.value *= factor;
            self.cross.correction *= factor;
            self.cross.add(weight * (dx / sx.scale) * (dy / sy.scale));
        }
        Ok(())
    }

    fn correlation(self) -> Option<f64> {
        let [x, y] = self.spread.map(|s| s.sum.value);
        (x > 0. && y > 0.).then(|| (self.cross.value / (x * y).sqrt()).clamp(-1., 1.))
    }
}

/// Constant-space weighted regression with signed Pearson correlation.
/// Feed all held predictions to one accumulator for a pooled coefficient;
/// averaging coefficients from different folds loses between-fold variation.
pub struct RegressionScores {
    scores: WeightedScores,
    paired: Paired,
}

impl Default for RegressionScores {
    fn default() -> Self {
        Self::new()
    }
}

impl RegressionScores {
    pub fn new() -> Self {
        Self {
            scores: WeightedScores::regression(),
            paired: Paired::default(),
        }
    }

    /// As in [`WeightedScores::push`]. Rejected rows leave both summaries intact.
    pub fn push(&mut self, actual: f64, prediction: f64, weight: f64) -> Result<()> {
        self.scores.check(weight)?;
        let mut paired = self.paired;
        if weight > 0. {
            paired.update(actual, prediction, self.scores.mass.value, weight)?;
        }
        self.scores.push(actual, prediction, weight)?;
        self.paired = paired;
        Ok(())
    }

    pub fn finish(self) -> Result<RegressionReport> {
        Ok(RegressionReport {
            overall: self.scores.finish()?,
            pearson: self.paired.correlation(),
        })
    }
}
