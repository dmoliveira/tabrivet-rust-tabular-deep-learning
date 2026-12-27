//! Post-hoc probability calibration for a frozen classifier. A single positive
//! temperature adjusts logits or the served mean, never the class order.
mod fit;

use super::{
    Benchmark, ClassScore, Embeddings, Metrics, Prediction, Predictor, Row, data, metrics, storage,
};
use crate::matrix::{CsrMatrix, DenseMatrix};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

// The interval is also [MIN, MAX] in inverse-temperature space. Bound the
// correction even if a small calibration split happens to be separable.
const MIN: f64 = 0.25;
const MAX: f64 = 4.;
const CACHE_BYTES: usize = 8 << 20;
const LOGITS: u32 = 1;
const MEAN: u32 = 2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    version: u32,
    model_sha256: String,
    calibration_sha256: String,
    rows: u64,
    temperature: f64,
}

impl Parameters {
    fn digest(&self) -> Result<String> {
        let mut hash = Sha256::new();
        hash.update(format!("tabrivet-temperature-v{}\0", self.version));
        hash.update(serde_json::to_vec(self)?);
        Ok(hex::encode(hash.finalize()))
    }
}

/// A checksummed temperature bound to one classifier and its preprocessing.
/// Fit with [`Predictor::fit_temperature`], apply with [`Predictor::temperature_scaled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Temperature {
    parameters: Parameters,
    sha256: String,
}

impl Temperature {
    /// Divide logits (or log mean probabilities for shared members) by this
    /// number before softmax. Above one softens probabilities; below one
    /// sharpens them. One is the original model.
    pub fn value(&self) -> f64 {
        self.parameters.temperature
    }

    fn validate(&self) -> Result<()> {
        let p = &self.parameters;
        ensure!(
            matches!(p.version, LOGITS | MEAN)
                && p.rows >= 2
                && (MIN..=MAX).contains(&p.temperature)
                && [&p.model_sha256, &p.calibration_sha256]
                    .iter()
                    .all(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())),
            "invalid temperature parameters"
        );
        ensure!(p.digest()? == self.sha256, "temperature checksum mismatch");
        Ok(())
    }

    /// Atomically create a new JSON file.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        storage::atomic(path, false, |file| {
            Ok(serde_json::to_writer_pretty(file, self)?)
        })
    }

    /// Check the file size, format, temperature range and checksum.
    pub fn load(path: &Path) -> Result<Self> {
        let value: Self = storage::read_sidecar(path, "temperature")?;
        value.validate()?;
        Ok(value)
    }
}

/// In-sample log loss on the calibration split, **not** a test estimate.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TemperatureFit {
    pub rows: u64,
    pub log_loss_before: f64,
    pub log_loss_after: f64,
    /// Passes over stored scores. The network runs once per input batch.
    pub evaluations: usize,
    /// Temporary file size, zero if all scores fit in memory.
    pub spill_bytes: u64,
}

impl Predictor {
    fn temperature_version(&self) -> u32 {
        if self.profile.model.shared_members == 1 {
            LOGITS
        } else {
            MEAN
        }
    }

    fn calibration_scores(
        &self,
        path: &Path,
        batch_size: usize,
    ) -> Result<(data::Dataset, fit::Scores)> {
        let outputs = self.profile.schema.outputs();
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            let mut scores = fit::Scores::means(outputs.max(2), CACHE_BYTES);
            let split = data::scan_batches(path, &self.profile, batch_size, |batch| {
                let means = self.predict_encoded(batch, 1.)?;
                for (&label, mean) in batch.y.iter().zip(&means) {
                    let Prediction::Classification { probabilities, .. } = mean else {
                        unreachable!("checked classifier")
                    };
                    scores.push_mean(label as u8, probabilities)?;
                }
                Ok(())
            })?;
            return Ok((split, scores));
        }
        let mut scores = fit::Scores::new(outputs, CACHE_BYTES);
        let split = data::scan_batches(path, &self.profile, batch_size, |batch| {
            let raw = self.net.logits(batch)?;
            for (&label, row) in batch.y.iter().zip(raw.chunks_exact(outputs)) {
                scores.push(label as u8, row)?;
            }
            Ok(())
        })?;
        Ok((split, scores))
    }

    /// Minimize mean log loss over temperatures from 0.25 to 4 on a labeled
    /// CSV containing at least two distinct labels. Keep these examples
    /// separate from training, model selection and final evaluation.
    ///
    /// A shared classifier scales the final mean probabilities: raise each
    /// to `1/T` and normalize over every class. Zeros stay zero. The fit
    /// optimizes log loss on supported labels, keeping identity unless
    /// reported calibration loss (true-class floor `1e-15`) improves.
    ///
    /// Reads the input once. Above 8 MiB of cached scores, fitting uses a
    /// temporary file of `1 + 4 * output_width` bytes per example for a
    /// single network or `1 + 8 * classes` for shared members.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// let (temperature, fit) =
    ///     model.fit_temperature("examples/letters/calibration.csv".as_ref(), 256)?;
    /// temperature.save("temperature.json".as_ref())?;
    /// let scaled = model.temperature_scaled(&temperature)?;
    /// let report = scaled.classification_report("examples/letters/test.csv".as_ref(), 256)?;
    /// println!("T = {:.3}, test log loss = {:.4}", temperature.value(), report.metrics.score());
    /// # Ok(()) }
    /// ```
    pub fn fit_temperature(
        &self,
        path: &Path,
        batch_size: usize,
    ) -> Result<(Temperature, TemperatureFit)> {
        ensure!(
            self.profile.schema.task.is_classification(),
            "temperature scaling requires a classifier"
        );
        let (split, scores) = self.calibration_scores(path, batch_size)?;
        if let Some(inputs) = &self.checkpoint_inputs {
            ensure!(
                split.sha256 != inputs.train.sha256 && split.sha256 != inputs.validation.sha256,
                "temperature calibration requires a separate split from training and validation"
            );
        }
        let (temperature, fit) = scores.fit(split.rows)?;
        let parameters = Parameters {
            version: self.temperature_version(),
            model_sha256: self.content_sha256.clone(),
            calibration_sha256: split.sha256,
            rows: split.rows,
            temperature,
        };
        Ok((
            Temperature {
                sha256: parameters.digest()?,
                parameters,
            },
            fit,
        ))
    }

    /// Verify the temperature and model identity once, before serving rows.
    pub fn temperature_scaled<'a>(
        &'a self,
        temperature: &'a Temperature,
    ) -> Result<TemperatureScaled<'a>> {
        temperature.validate()?;
        ensure!(
            self.profile.schema.task.is_classification()
                && self.temperature_version() == temperature.parameters.version
                && self.content_sha256 == temperature.parameters.model_sha256,
            "temperature belongs to a different model"
        );
        Ok(TemperatureScaled {
            model: self,
            scale: temperature.value().recip(),
            calibration_sha256: &temperature.parameters.calibration_sha256,
        })
    }
}

/// A classifier with temperature-adjusted probabilities. Class IDs, ranks
/// and tie breaks use the original logits or unscaled mean probabilities,
/// even if adjusted probabilities underflow.
pub struct TemperatureScaled<'a> {
    model: &'a Predictor,
    scale: f64,
    calibration_sha256: &'a str,
}

impl<'a> TemperatureScaled<'a> {
    /// Reuse a CPU workspace for [class shortlists](super::ClassSession).
    /// As in [`Self::top_classes`], calibration changes probabilities but
    /// never the selected labels or their order.
    pub fn class_session(&self, k: usize) -> Result<super::ClassSession<'a>> {
        super::ClassSession::new(std::slice::from_ref(self.model), k, self.scale)
    }

    /// Score one row in schema order.
    pub fn predict(&self, row: Row<'_>) -> Result<Prediction> {
        self.model.predict_at(row, self.scale)
    }

    /// Score a nonempty batch, retaining input order.
    pub fn predict_batch(&self, rows: &[Row<'_>]) -> Result<Vec<Prediction>> {
        self.model.predict_batch_at(rows, self.scale)
    }

    /// Adjust probabilities for fitted dense inputs, as in [`Predictor::predict_transformed`].
    pub fn predict_transformed(&self, inputs: &DenseMatrix) -> Result<Vec<Prediction>> {
        self.model.predict_transformed_at(inputs, self.scale)
    }

    /// Adjust probabilities for fitted CSR inputs on CPU, as in [`Predictor::predict_sparse`].
    pub fn predict_sparse(&self, inputs: &CsrMatrix) -> Result<Vec<Prediction>> {
        self.model.predict_sparse_at(inputs, self.scale)
    }

    /// Adjust predictions from [`Predictor::predict_embeddings`] (single network only).
    pub fn predict_embeddings(&self, vectors: &Embeddings) -> Result<Vec<Prediction>> {
        self.model.predict_embeddings_at(vectors, self.scale)
    }

    /// Write class IDs and all probabilities to a new CSV. Labels are optional.
    pub fn predict_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        self.model
            .predict_csv_at(input, output, batch_size, self.scale)
    }

    /// Keep probabilities from the full distribution, not just the shortlist.
    pub fn top_classes(&self, row: Row<'_>, k: usize) -> Result<Vec<ClassScore>> {
        self.model.top_classes_at(row, k, self.scale)
    }

    /// Return the `k` highest scoring classes for each row of a nonempty batch.
    pub fn top_classes_batch(&self, rows: &[Row<'_>], k: usize) -> Result<Vec<Vec<ClassScore>>> {
        self.model.top_classes_batch_at(rows, k, self.scale)
    }

    /// As in [`Predictor::top_classes_transformed`], with adjusted probabilities
    /// and the original class order. Use the model's fitted dense inputs.
    pub fn top_classes_transformed(
        &self,
        inputs: &DenseMatrix,
        k: usize,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.model.top_classes_transformed_at(inputs, k, self.scale)
    }

    /// CPU class shortlists from fitted CSR inputs with adjusted probabilities.
    pub fn top_classes_sparse(&self, inputs: &CsrMatrix, k: usize) -> Result<Vec<Vec<ClassScore>>> {
        self.model.top_classes_sparse_at(inputs, k, self.scale)
    }

    /// Rank classes from unmodified embeddings (single network only).
    pub fn top_classes_embeddings(
        &self,
        vectors: &Embeddings,
        k: usize,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.model.top_classes_embeddings_at(vectors, k, self.scale)
    }

    /// Stream shortlists to a new CSV. Labels are optional.
    pub fn top_classes_csv(
        &self,
        input: &Path,
        output: &Path,
        batch_size: usize,
        k: usize,
    ) -> Result<u64> {
        self.model
            .top_classes_csv_at(input, output, batch_size, k, self.scale)
    }

    /// Time scoring and scaled probability decoding just as in [`Predictor::benchmark`].
    pub fn benchmark(&self, path: &Path, batch_size: usize, passes: usize) -> Result<Benchmark> {
        self.model
            .benchmark_at(path, batch_size, passes, self.scale)
    }

    fn scan(
        &self,
        path: &Path,
        batch_size: usize,
        visit: impl FnMut(&data::Batch) -> Result<()>,
    ) -> Result<()> {
        let split = data::scan_batches(path, &self.model.profile, batch_size, visit)?;
        ensure!(
            split.sha256 != self.calibration_sha256,
            "evaluate on different rows from temperature calibration"
        );
        Ok(())
    }

    /// Evaluate log loss and class decisions on a fresh labeled split.
    pub fn evaluate(&self, path: &Path, batch_size: usize) -> Result<Metrics> {
        let mut summary =
            metrics::Reducer::classifier(self.model.profile.schema.classes.unwrap_or(2));
        self.scan(path, batch_size, |batch| {
            #[cfg(not(feature = "torch"))]
            if self.model.profile.model.shared_members > 1 {
                let means = self.model.predict_encoded(batch, self.scale)?;
                for (&label, mean) in batch.y.iter().zip(&means) {
                    summary.add_mean(label, mean);
                }
                return Ok(());
            }
            let raw = self.model.net.logits(batch)?;
            let rows = raw.chunks_exact(self.model.profile.schema.outputs());
            for (&label, logits) in batch.y.iter().zip(rows) {
                summary.add_class(label as usize, logits, self.scale, |_| {});
            }
            Ok(())
        })?;
        summary.finish()
    }

    /// Evaluate confidence bins, Brier score, class errors and ranking metrics
    /// on fresh labels. Binary curves may require temporary disk space.
    pub fn classification_report(
        &self,
        path: &Path,
        batch_size: usize,
    ) -> Result<metrics::ClassificationReport> {
        self.classification_report_with_review(path, batch_size, &[])
    }

    /// As in [`Predictor::classification_report_with_review`]. A positive
    /// temperature leaves raw score order, ties and review metrics unchanged.
    pub fn classification_report_with_review(
        &self,
        path: &Path,
        batch_size: usize,
        percentages: &[u8],
    ) -> Result<metrics::ClassificationReport> {
        self.classification_report_with_options(
            path,
            batch_size,
            metrics::ClassificationOptions {
                review_percent: percentages,
                ..Default::default()
            },
        )
    }

    /// Additional diagnostics use the probabilities after temperature scaling.
    pub fn classification_report_with_options(
        &self,
        path: &Path,
        batch_size: usize,
        options: metrics::ClassificationOptions<'_>,
    ) -> Result<metrics::ClassificationReport> {
        let mut report = metrics::ClassificationScores::configured(
            self.model.profile.schema.classes.unwrap_or(2),
            options,
        )?;
        self.scan(path, batch_size, |batch| {
            report.batch(
                &self.model.net,
                &self.model.profile,
                batch,
                None,
                self.scale,
            )
        })?;
        report.finish()
    }

    /// As in [`Predictor::grouped_classification_report`], using scaled
    /// probabilities on a fresh split. Binary ranking still uses the raw
    /// logit or unscaled mean probability of class 1.
    pub fn grouped_classification_report(
        &self,
        path: &Path,
        group_by: &str,
        batch_size: usize,
        percentages: &[u8],
    ) -> Result<metrics::GroupedClassificationReport> {
        self.model.grouped_report_at(
            path,
            group_by,
            batch_size,
            percentages,
            self.scale,
            Some(self.calibration_sha256),
        )
    }
}
