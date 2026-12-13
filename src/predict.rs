//! Reuse one loaded network for in-process or CSV inference.
use crate::{
    artifact,
    config::Task,
    data::{self, Batch, Profile},
    device::Backend,
    metrics::{self, Metrics, Prediction},
    model::Network,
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
}

impl Predictor {
    pub fn load(path: &Path, device: Backend) -> Result<Self> {
        let bundle = artifact::load(path)?;
        let net = Network::load(bundle.weights, device.device()?, false)?;
        Ok(Self {
            profile: bundle.header.profile,
            net,
        })
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// Supply features in profile order. None represents a missing value.
    pub fn predict(&self, values: &[Option<f32>]) -> Result<Prediction> {
        let logits = self.score(&[values])?;
        Ok(metrics::decode(&self.profile, &logits))
    }

    /// Score a nonempty batch with one forward pass. Returns one prediction
    /// per row in input order. Split larger inputs into bounded batches.
    pub fn predict_batch(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<Prediction>> {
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
        let mut batch = Batch {
            x: Vec::with_capacity(rows.len() * width * 2),
            y: Vec::with_capacity(rows.len()),
        };
        let mut values = Vec::with_capacity(width);
        for (i, row) in rows.iter().enumerate() {
            let row = row.as_ref();
            ensure!(row.len() == width, "row {} width differs from model", i + 1);
            ensure!(
                row.iter().flatten().all(|v| v.is_finite()),
                "non-finite input in row {}, use None for missing values",
                i + 1
            );
            values.clear();
            values.extend(row.iter().map(|x| x.unwrap_or(f32::NAN)));
            batch.append(profile, &values, 0.)?;
        }
        self.net.logits(&batch)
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
