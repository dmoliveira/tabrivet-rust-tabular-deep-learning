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
        ensure!(
            values.len() == self.profile.columns.len(),
            "row width differs from model"
        );
        ensure!(
            values.iter().flatten().all(|v| v.is_finite()),
            "non-finite input, use None for missing values"
        );
        let values: Vec<_> = values.iter().map(|x| x.unwrap_or(f32::NAN)).collect();
        let mut batch = Batch::default();
        batch.append(&self.profile, &values, 0.)?;
        Ok(metrics::decode(&self.profile, &self.net.logits(&batch)?))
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
