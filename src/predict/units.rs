//! Decoder kernels and member reductions return unscaled model units.
//! Only the public scoring boundary converts the completed prediction.
use super::{Prediction, Predictor, Profile, Row};
use crate::{Schema, TargetTransform, Task};
use anyhow::{Result, ensure};

impl Schema {
    pub(crate) fn restore_output(&self, value: f64, offset: Option<f64>) -> Result<f64> {
        ensure!(
            self.offset_column.is_some() == offset.is_some(),
            "provide the configured offset for every prediction"
        );
        let amount = self.target_transform.inverse(value)?;
        if let Some(offset) = offset {
            ensure!(offset.is_finite(), "expected a finite offset");
            let result = amount + offset;
            ensure!(result.is_finite(), "offset reconstruction overflow");
            Ok(result)
        } else {
            Ok(amount)
        }
    }
}

impl Profile {
    pub(crate) fn output(&self, mut value: Prediction, offset: Option<f64>) -> Result<Prediction> {
        if let Prediction::Regression { prediction } = &mut value {
            *prediction = self.schema.restore_output(*prediction, offset)?;
        }
        Ok(value)
    }

    pub(crate) fn outputs_in_target_units(
        &self,
        mut values: Vec<Prediction>,
    ) -> Result<Vec<Prediction>> {
        ensure!(
            self.schema.offset_column.is_none(),
            "model requires a known offset; use predict_with_offsets or predict_csv"
        );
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
    /// Predict a final value with the known, row-specific starting value.
    pub fn predict_with_offset(&self, row: Row<'_>, offset: f64) -> Result<Prediction> {
        ensure!(
            self.profile.schema.offset_column.is_some() && offset.is_finite(),
            "expected an offset model and a finite offset"
        );
        self.profile.output(self.predict_at(row, 1.)?, Some(offset))
    }

    /// Each input stays paired with its own known offset through the batch.
    pub fn predict_with_offsets(&self, rows: &[(Row<'_>, f64)]) -> Result<Vec<Prediction>> {
        ensure!(
            self.profile.schema.offset_column.is_some() && rows.iter().all(|(_, v)| v.is_finite()),
            "expected an offset model and finite offsets"
        );
        self.profile.validate_batch(rows.len())?;
        let inputs: Vec<_> = rows.iter().map(|(row, _)| *row).collect();
        self.predict_batch_at(&inputs, 1.)?
            .into_iter()
            .zip(rows)
            .map(|(p, (_, o))| self.profile.output(p, Some(*o)))
            .collect()
    }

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

#[test]
fn overflowing_reconstruction_is_an_error() {
    let mut schema = Schema::new(Task::Regression, "end", vec!["x".into()]);
    schema.offset_column = Some("start".into());
    assert!(schema.restore_output(f64::MAX, Some(f64::MAX)).is_err());
    assert!(schema.restore_output(1., None).is_err());
    assert!(schema.restore_output(1., Some(f64::NAN)).is_err());
}
