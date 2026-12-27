//! Decoder kernels and member reductions return unscaled model units.
//! Only the public scoring boundary converts the completed prediction.
use super::{Prediction, Predictor, Profile, Row};
use crate::{TargetTransform, Task};
use anyhow::{Result, ensure};

impl Profile {
    pub(crate) fn output(&self, mut value: Prediction) -> Result<Prediction> {
        if let Prediction::Regression { prediction } = &mut value {
            *prediction = self.schema.target_transform.inverse(*prediction)?;
        }
        Ok(value)
    }

    pub(crate) fn outputs_in_target_units(
        &self,
        mut values: Vec<Prediction>,
    ) -> Result<Vec<Prediction>> {
        if self.schema.target_transform != TargetTransform::Identity {
            for value in &mut values {
                if let Prediction::Regression { prediction } = value {
                    *prediction = self.schema.target_transform.inverse(*prediction)?;
                }
            }
        }
        Ok(values)
    }
}

impl Predictor {
    /// Return unscaled `log1p` values before the inverse, for combining
    /// independent models. Apply [`TargetTransform::inverse`] once to the mean.
    pub fn predict_log1p_batch(&self, rows: &[Row<'_>]) -> Result<Vec<f64>> {
        ensure!(
            self.profile.schema.task == Task::Regression
                && self.profile.schema.target_transform == TargetTransform::Log1p,
            "expected a log1p regression model"
        );
        self.predict_batch_at(rows, 1.)?
            .into_iter()
            .map(|p| {
                let Prediction::Regression { prediction } = p else {
                    unreachable!()
                };
                ensure!(prediction.is_finite(), "non-finite log1p prediction");
                Ok(prediction)
            })
            .collect()
    }
}
