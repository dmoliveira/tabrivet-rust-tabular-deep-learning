use super::{Metrics, Sum};
use crate::metrics::deviance;
use anyhow::{Result, ensure};

// Keep second moments relative to the largest magnitude seen. Squaring
// a perfectly representable external error (e.g. 1e-200) can lose it.
#[derive(Clone, Copy, Default)]
pub(super) struct Squares {
    pub(super) scale: f64,
    pub(super) sum: Sum,
}

impl Squares {
    pub(super) fn add(&mut self, x: f64, w: f64) {
        let x = x.abs();
        if x == 0. {
            return;
        }
        if x > self.scale {
            let factor = (self.scale / x).powi(2);
            self.sum.value *= factor;
            self.sum.correction *= factor;
            self.scale = x;
        }
        self.sum.add(w * (x / self.scale).powi(2));
    }

    pub(super) fn rms(&self, mass: f64) -> f64 {
        self.scale * (self.sum.value / mass).sqrt()
    }
}

enum Kind {
    Regression {
        origin: f64,
        mean: f64,
        variance: Squares,
    },
    Poisson {
        deviance: Sum,
    },
    Quantile {
        q: f64,
        pinball: Sum,
        covered: Sum,
    },
}

pub(super) struct Numeric {
    kind: Kind,
    absolute: Sum,
    squared: Squares,
}

impl Numeric {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            absolute: Sum::default(),
            squared: Squares::default(),
        }
    }

    pub fn regression() -> Self {
        Self::new(Kind::Regression {
            origin: 0.,
            mean: 0.,
            variance: Squares::default(),
        })
    }

    pub fn poisson() -> Self {
        Self::new(Kind::Poisson {
            deviance: Sum::default(),
        })
    }

    pub fn quantile(q: f64) -> Self {
        Self::new(Kind::Quantile {
            q,
            pinball: Sum::default(),
            covered: Sum::default(),
        })
    }

    pub fn push(&mut self, y: f64, prediction: f64, w: f64, mass: f64) -> Result<()> {
        ensure!(
            y.is_finite() && prediction.is_finite(),
            "expected finite target and prediction"
        );
        if matches!(self.kind, Kind::Poisson { .. }) {
            ensure!(
                (0.0..=16_777_216.).contains(&y) && y.fract() == 0. && prediction > 0.,
                "expected integer count 0..16777216 and positive rate"
            );
        }
        if w == 0. {
            return Ok(());
        }
        let error = y - prediction;
        ensure!(error.is_finite(), "prediction error overflow");
        if let Kind::Quantile {
            q,
            pinball,
            covered,
        } = &mut self.kind
        {
            *pinball = pinball.checked_add(w * (*q * error).max((*q - 1.) * error))?;
            if error <= 0. {
                covered.add(w);
            }
            return Ok(());
        }
        let absolute = self.absolute.checked_add(w * error.abs())?;
        match &mut self.kind {
            Kind::Regression {
                origin,
                mean,
                variance,
            } => {
                // Merge the next observation into the previous weighted
                // population. Center on the first positive row to keep
                // small spreads around a large common offset.
                if mass == 0. {
                    *origin = y;
                } else {
                    let delta = (y - *origin) - *mean;
                    ensure!(delta.is_finite(), "target spread overflow");
                    let next = *mean + delta * (w / (mass + w));
                    ensure!(next.is_finite(), "target mean overflow");
                    variance.add(delta, w * (mass / (mass + w)));
                    *mean = next;
                }
            }
            Kind::Poisson { deviance: total } => {
                *total = total.checked_add(w * deviance(y, prediction))?;
            }
            Kind::Quantile { .. } => unreachable!(),
        }
        self.absolute = absolute;
        self.squared.add(error, w);
        Ok(())
    }

    pub fn finish(self, rows: u64, mass: f64) -> Metrics {
        match self.kind {
            Kind::Regression { variance, .. } => Metrics::Regression {
                rows,
                rmse: self.squared.rms(mass),
                mae: self.absolute.value / mass,
                r2: (variance.scale > 0.).then(|| {
                    let relative = self.squared.scale / variance.scale;
                    1. - (relative * (self.squared.sum.value / variance.sum.value).sqrt()).powi(2)
                }),
            },
            Kind::Poisson { deviance } => Metrics::Poisson {
                rows,
                mean_deviance: deviance.value / mass,
                rmse: self.squared.rms(mass),
                mae: self.absolute.value / mass,
            },
            Kind::Quantile {
                q,
                pinball,
                covered,
            } => Metrics::Quantile {
                rows,
                quantile: q,
                pinball: pinball.value / mass,
                coverage: covered.value / mass,
            },
        }
    }
}

impl Sum {
    fn checked_add(mut self, term: f64) -> Result<Self> {
        self.add(term);
        ensure!(self.value.is_finite(), "weighted sum overflow");
        Ok(self)
    }
}
