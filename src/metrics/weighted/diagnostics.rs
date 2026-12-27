use super::{Sum, WeightedReport, WeightedScores, numeric::Squares};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::collections::BTreeMap;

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

/// Held-out error decomposition. Group identifiers stay private.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupedRegressionReport {
    pub overall: WeightedReport,
    pub contributing_groups: usize,
    pub zero_mass_groups: usize,
    /// RMS of group mean residuals, weighted by positive group mass.
    pub bias_rms: f64,
    /// RMS after centering each residual on its group's weighted mean.
    pub within_group_rms: f64,
}

#[derive(Clone, Copy, Default)]
struct Residual {
    mass: Sum,
    error: Axis,
    // The centered axis preserves tiny spreads around a large offset. Store
    // a separate scaled first moment so a large final weight cannot cancel
    // almost all of the origin when recovering a mean near zero.
    scale: f64,
    signed: Sum,
}

impl Residual {
    fn update(&mut self, error: f64, weight: f64, within: &mut Squares) -> Result<()> {
        let mass = self.mass.value;
        let delta = self.error.update(error, mass, weight)?;
        self.mass.add(weight);
        within.add(delta, weight * (mass / self.mass.value));
        if error.abs() > self.scale {
            let factor = self.scale / error.abs();
            self.signed.value *= factor;
            self.signed.correction *= factor;
            self.scale = error.abs();
        }
        if self.scale > 0. {
            self.signed.add(weight * (error / self.scale));
        }
        Ok(())
    }
}

/// Stream interleaved groups across batches using one summary per distinct
/// key. A zero-weight row still counts toward the distinct-group limit.
pub struct GroupedRegressionScores<K> {
    scores: WeightedScores,
    groups: BTreeMap<K, Residual>,
    limit: usize,
    within: Squares,
}

impl<K: Ord> GroupedRegressionScores<K> {
    pub fn new(max_groups: usize) -> Result<Self> {
        ensure!(max_groups > 0, "expected a positive group limit");
        Ok(Self {
            scores: WeightedScores::regression(),
            groups: BTreeMap::new(),
            limit: max_groups,
            within: Squares::default(),
        })
    }

    /// The supplied key need not be a model feature. Invalid rows have no effect.
    pub fn push(&mut self, group: K, actual: f64, prediction: f64, weight: f64) -> Result<()> {
        self.scores.check(weight)?;
        let previous = self.groups.get(&group);
        ensure!(
            previous.is_some() || self.groups.len() < self.limit,
            "group limit exceeded"
        );
        let mut next = previous.copied().unwrap_or_default();
        let mut within = self.within;
        if weight > 0. {
            next.update(prediction - actual, weight, &mut within)?;
        }
        self.scores.push(actual, prediction, weight)?;
        self.groups.insert(group, next);
        self.within = within;
        Ok(())
    }

    /// RMSE squared equals the sum of the two squared components.
    pub fn finish(self) -> Result<GroupedRegressionReport> {
        let overall = self.scores.finish()?;
        let mut bias = Squares::default();
        let mut contributing_groups = 0;
        for group in self.groups.values().filter(|g| g.mass.value > 0.) {
            let mean = group.scale * (group.signed.value / group.mass.value).clamp(-1., 1.);
            ensure!(mean.is_finite(), "group residual mean overflow");
            bias.add(mean, group.mass.value);
            contributing_groups += 1;
        }
        Ok(GroupedRegressionReport {
            bias_rms: bias.rms(overall.weight_sum),
            within_group_rms: self.within.rms(overall.weight_sum),
            contributing_groups,
            zero_mass_groups: self.groups.len() - contributing_groups,
            overall,
        })
    }
}
