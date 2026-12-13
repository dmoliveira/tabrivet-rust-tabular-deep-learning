//! Reuse one loaded network for in-process or CSV inference.
#[cfg(all(test, feature = "torch"))]
mod tests;

use crate::{
    artifact,
    config::Task,
    data::{self, Profile},
    device::Backend,
    metrics::{self, Metrics, Prediction},
    model::{Network, row},
    storage,
};
use anyhow::{Result, ensure};
use std::path::Path;

/// A reusable model with fitted normalization and no training state.
///
/// ```no_run
/// use std::path::Path;
/// use tabrivet::{Predictor, device::Backend};
///
/// # fn main() -> anyhow::Result<()> {
/// let model = Predictor::load(Path::new("runs/flowers/best.safetensors"), Backend::Cpu)?;
/// let rows = [[Some(5.1), Some(3.5), Some(1.4), Some(0.2)],
///             [Some(6.6), None, Some(4.6), Some(1.3)]];
/// let predictions = model.predict_batch(&rows)?;
/// assert_eq!(predictions.len(), rows.len());
/// # Ok(()) }
/// ```
pub struct Predictor {
    profile: Profile,
    net: Network,
    #[cfg(feature = "torch")]
    single: Option<row::RowNetwork>,
}

impl Predictor {
    #[cfg(feature = "torch")]
    pub fn load(path: &Path, device: Backend) -> Result<Self> {
        let device = device.device()?;
        artifact::with_verified(path, |state| {
            let net = Network::load(state.weights()?, device, false)?;
            let single = if device == tch::Device::Cpu {
                row::RowNetwork::cache(&state)
            } else {
                None
            };
            Ok(Self {
                profile: state.header.profile,
                net,
                single,
            })
        })
    }

    #[cfg(not(feature = "torch"))]
    pub fn load(path: &Path, device: Backend) -> Result<Self> {
        device.resolve()?;
        artifact::with_verified(path, |state| {
            let net = Network::pack(&state);
            Ok(Self {
                profile: state.header.profile,
                net,
            })
        })
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// Supply features in profile order. None represents a missing value.
    /// Small CPU networks use a packed single-row kernel. As with different
    /// batch sizes, float32 reduction order can change the last few digits.
    pub fn predict(&self, values: &[Option<f32>]) -> Result<Prediction> {
        #[cfg(feature = "torch")]
        let single = self.single.as_ref();
        #[cfg(not(feature = "torch"))]
        let single = Network::compact(&self.profile).then_some(&self.net);
        if let Some(single) = single {
            let width = self.profile.model.width;
            let mut encoded = [0.; 2 * row::MAX_FEATURES];
            let input = &mut encoded[..2 * self.profile.columns.len()];
            self.encode(values, input, 1)?;
            let mut raw = [0.; row::MAX_WIDTH];
            let logits = &mut raw[..self.profile.schema.outputs()];
            single.forward(
                input,
                &mut [0.; row::MAX_WIDTH][..width],
                &mut [0.; row::MAX_WIDTH][..width],
                logits,
            )?;
            return Ok(metrics::decode(&self.profile, logits));
        }
        let logits = self.score(&[values])?;
        Ok(metrics::decode(&self.profile, &logits))
    }

    /// Score a nonempty batch with one forward pass. Returns one prediction
    /// per row in input order. Split larger inputs into bounded batches.
    pub fn predict_batch(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<Prediction>> {
        if let [row] = rows {
            return Ok(vec![self.predict(row.as_ref())?]);
        }
        let logits = self.score(rows)?;
        Ok(logits
            .chunks_exact(self.profile.schema.outputs())
            .map(|row| metrics::decode(&self.profile, row))
            .collect())
    }

    fn score(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<f32>> {
        let profile = &self.profile;
        profile.model.validate_batch(&profile.schema, rows.len())?;
        let width = profile.columns.len();
        let mut inputs = vec![0.; rows.len() * width * 2];
        for (i, (row, out)) in rows
            .iter()
            .zip(inputs.chunks_exact_mut(width * 2))
            .enumerate()
        {
            self.encode(row.as_ref(), out, i + 1)?;
        }
        self.net.score(&inputs, rows.len())
    }

    // Same [normalized values, missing flags] layout as CSV batches. Write
    // straight into a zeroed model input without placeholder targets.
    fn encode(&self, row: &[Option<f32>], out: &mut [f32], number: usize) -> Result<()> {
        let scales = &self.profile.columns;
        ensure!(
            row.len() == scales.len(),
            "row {number} width differs from model"
        );
        let (values, missing) = out.split_at_mut(scales.len());
        for ((&input, scale), (value, flag)) in
            row.iter().zip(scales).zip(values.iter_mut().zip(missing))
        {
            if let Some(x) = input {
                ensure!(
                    x.is_finite(),
                    "non-finite input in row {number}, use None for missing values"
                );
                *value = scale.normalize(x);
                ensure!(value.is_finite(), "feature overflow after normalization");
            } else {
                *flag = 1.;
            }
        }
        Ok(())
    }

    pub fn evaluate(&self, path: &Path, batch_size: usize) -> Result<Metrics> {
        metrics::evaluate(&self.net, &self.profile, path, batch_size)
    }

    /// Write predictions in input order. Refuse to overwrite an existing path.
    pub fn predict_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        storage::atomic(output, false, |file| {
            let mut writer = csv::Writer::from_writer(file);
            let mut headers = vec!["prediction".to_string()];
            if self.profile.schema.task != Task::Regression {
                headers.extend(
                    (0..self.profile.schema.classes.unwrap_or(2))
                        .map(|i| format!("probability_{i}")),
                );
            }
            writer.write_record(headers)?;
            let rows = data::batches(input, &self.profile, false, batch_size, |batch| {
                let raw = self.net.logits(batch)?;
                for logits in raw.chunks_exact(self.profile.schema.outputs()) {
                    match metrics::decode(&self.profile, logits) {
                        Prediction::Regression { prediction } => writer.serialize((prediction,))?,
                        Prediction::Classification {
                            prediction,
                            probabilities,
                        } => writer.serialize((prediction, probabilities))?,
                    }
                }
                Ok(())
            })?;
            writer.flush()?;
            Ok(rows)
        })
    }
}
