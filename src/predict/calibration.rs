//! Split conformal prediction. The calibration split must be independent
//! of fitting and model selection. Coverage is marginal under exchangeability.
mod selection;

use super::{Predictor, Row, row::RowNetwork};
use crate::{Prediction, Task, data, metrics, storage};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    version: u32,
    model_sha256: String,
    calibration_sha256: String,
    task: Task,
    rows: u64,
    coverage_percent: u8,
    rank: u64,
    threshold: f64,
}

impl Parameters {
    fn digest(&self) -> Result<String> {
        let mut hash = Sha256::new();
        hash.update(b"tabrivet-calibration-v1\0");
        hash.update(serde_json::to_vec(self)?);
        Ok(hex::encode(hash.finalize()))
    }
}

/// A small, checksummed calibration file bound to one exact model.
/// Create it with [`Predictor::calibrate`] and apply it with [`Predictor::calibrated`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    parameters: Parameters,
    sha256: String,
}

impl Calibration {
    /// Requested marginal coverage as a whole percentage, e.g. 90.
    pub fn coverage_percent(&self) -> u8 {
        self.parameters.coverage_percent
    }

    /// Number of labeled examples used to choose the cutoff.
    pub fn rows(&self) -> u64 {
        self.parameters.rows
    }

    /// Absolute residual radius, or maximum allowed `1 - probability`.
    pub fn threshold(&self) -> f64 {
        self.parameters.threshold
    }

    fn validate(&self) -> Result<()> {
        let p = &self.parameters;
        ensure!(
            p.version == 1 && p.task != Task::Ranking,
            "unsupported calibration format or task"
        );
        ensure!(
            selection::index(p.rows, p.coverage_percent).is_some_and(|i| i + 1 == p.rank)
                && p.threshold.is_finite()
                && p.threshold >= 0.
                && (!p.task.is_classification() || p.threshold <= 1.)
                && [&p.model_sha256, &p.calibration_sha256]
                    .iter()
                    .all(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())),
            "invalid calibration parameters"
        );
        ensure!(self.sha256 == p.digest()?, "calibration checksum mismatch");
        Ok(())
    }

    /// Write a new JSON file atomically. Existing files are protected.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        storage::atomic(path, false, |file| {
            Ok(serde_json::to_writer_pretty(file, self)?)
        })
    }

    /// Read and verify a calibration file. Model identity is checked on binding.
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("cannot open calibration {}", path.display()))?;
        let mut bytes = Vec::new();
        file.take(4097).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 4096, "oversized calibration file");
        let value: Self = serde_json::from_slice(&bytes).context("invalid calibration JSON")?;
        value.validate()?;
        Ok(value)
    }
}

/// A prediction with an inclusive interval or a set of possible class IDs.
/// Class sets can be empty. The point prediction is always included as a separate field.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Region {
    Interval {
        prediction: f64,
        lower: f64,
        upper: f64,
    },
    Classes {
        prediction: usize,
        classes: Vec<usize>,
    },
}

/// Empirical coverage and the size of a prediction region on labeled rows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Coverage {
    pub rows: u64,
    pub covered: u64,
    pub coverage: f64,
    pub target_coverage: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_width: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_set_size: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub empty_sets: Option<u64>,
}

/// A borrowed predictor and its matching split-conformal cutoff.
pub struct Calibrated<'a> {
    model: &'a Predictor,
    cutoff: &'a Calibration,
    kernel: Kernel<'a>,
}

// GEMM can round identical rows differently depending on their position
// in a tile. A single bit at the cutoff changes set membership. Use the
// same row kernel for calibration and serving on CPU, for every batch size.
enum Kernel<'a> {
    Native(&'a RowNetwork),
    #[cfg(feature = "torch")]
    Packed(RowNetwork),
    #[cfg(feature = "torch")]
    Accelerator(&'a crate::model::Network),
}

impl<'a> Kernel<'a> {
    fn new(model: &'a Predictor) -> Result<Self> {
        #[cfg(not(feature = "torch"))]
        return Ok(Self::Native(&model.net));
        #[cfg(feature = "torch")]
        if let Some(net) = &model.single {
            Ok(Self::Native(net))
        } else if model.net.weights[0].device() == tch::Device::Cpu {
            Ok(Self::Packed(RowNetwork::from_cpu(&model.net.weights)?))
        } else {
            Ok(Self::Accelerator(&model.net))
        }
    }

    fn score(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        match self {
            Self::Native(net) => net.score(x, rows),
            #[cfg(feature = "torch")]
            Self::Packed(net) => net.score(x, rows),
            #[cfg(feature = "torch")]
            Self::Accelerator(net) => net.score(x, rows),
        }
    }
}

impl Predictor {
    /// Fit a conformal threshold to a **separate labeled split**. Use 1–99
    /// for `coverage_percent`. Exact selection spills to a temporary file
    /// above 1,048,576 rows. Ranking requires group-specific methods.
    pub fn calibrate(
        &self,
        path: &Path,
        batch_size: usize,
        coverage_percent: u8,
    ) -> Result<Calibration> {
        let task = self.profile.schema.task;
        ensure!(
            task != Task::Ranking,
            "ranking does not support row-wise calibration"
        );
        ensure!(
            (1..100).contains(&coverage_percent),
            "coverage must be a whole percentage from 1 to 99"
        );
        let kernel = Kernel::new(self)?;
        let mut scores = selection::Scores::default();
        let split = data::scan_batches(path, &self.profile, batch_size, |batch| {
            let raw = kernel.score(&batch.x, batch.y.len())?;
            for (logits, &y) in raw
                .chunks_exact(self.profile.schema.outputs())
                .zip(&batch.y)
            {
                let score = match metrics::decode(&self.profile, logits) {
                    Prediction::Regression { prediction } => (prediction - f64::from(y)).abs(),
                    Prediction::Classification { probabilities, .. } => {
                        1. - probabilities[y as usize]
                    }
                    Prediction::Ranking { .. } => unreachable!(),
                };
                scores.push(score)?;
            }
            Ok(())
        })?;
        if let Some(inputs) = &self.checkpoint_inputs {
            ensure!(
                split.sha256 != inputs.train.sha256 && split.sha256 != inputs.validation.sha256,
                "calibration requires a separate split from training and validation"
            );
        }
        let index = selection::index(split.rows, coverage_percent)
            .context("too few calibration rows for a finite cutoff; add rows or lower coverage")?;
        let parameters = Parameters {
            version: 1,
            task,
            model_sha256: self.content_sha256.clone(),
            calibration_sha256: split.sha256,
            rows: split.rows,
            coverage_percent,
            rank: index + 1,
            threshold: scores.select(index)?,
        };
        Ok(Calibration {
            sha256: parameters.digest()?,
            parameters,
        })
    }

    /// Check model identity once, then reuse the returned view for prediction.
    pub fn calibrated<'a>(&'a self, cutoff: &'a Calibration) -> Result<Calibrated<'a>> {
        cutoff.validate()?;
        ensure!(
            self.content_sha256 == cutoff.parameters.model_sha256
                && self.profile.schema.task == cutoff.parameters.task,
            "calibration belongs to a different model"
        );
        Ok(Calibrated {
            model: self,
            cutoff,
            kernel: Kernel::new(self)?,
        })
    }
}

impl Calibrated<'_> {
    fn region(&self, point: Prediction) -> Result<Region> {
        let threshold = self.cutoff.threshold();
        match point {
            Prediction::Regression { prediction } => {
                let lower = if self.cutoff.parameters.task == Task::Poisson {
                    (prediction - threshold).max(0.)
                } else {
                    prediction - threshold
                };
                let upper = prediction + threshold;
                ensure!(
                    lower.is_finite() && upper.is_finite(),
                    "non-finite prediction interval"
                );
                Ok(Region::Interval {
                    prediction,
                    lower,
                    upper,
                })
            }
            Prediction::Classification {
                prediction,
                probabilities,
            } => {
                let classes = probabilities
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &p)| (1. - p <= threshold).then_some(i))
                    .collect();
                Ok(Region::Classes {
                    prediction,
                    classes,
                })
            }
            Prediction::Ranking { .. } => anyhow::bail!("ranking does not support calibration"),
        }
    }

    /// Predict a region for one numeric row.
    pub fn predict(&self, values: &[Option<f32>]) -> Result<Region> {
        self.predict_mixed(values, &[])
    }

    /// Predict a batch of numeric rows in input order.
    pub fn predict_batch(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<Region>> {
        self.regions(rows.iter().map(|row| Row::new(row.as_ref(), &[])))
    }

    /// Predict a region for one numeric and categorical row.
    pub fn predict_mixed(
        &self,
        values: &[Option<f32>],
        categories: &[Option<&str>],
    ) -> Result<Region> {
        #[cfg(feature = "torch")]
        if let Kernel::Packed(net) = &self.kernel {
            let input = self
                .model
                .encode_batch([Row::new(values, categories)].into_iter())?;
            return self.region(metrics::decode(&self.model.profile, &net.score(&input, 1)?));
        }
        self.region(self.model.predict_mixed(values, categories)?)
    }

    /// Predict a batch of regions in input order.
    pub fn predict_mixed_batch(&self, rows: &[Row<'_>]) -> Result<Vec<Region>> {
        self.regions(rows.iter().copied())
    }

    fn regions<'a>(&self, rows: impl ExactSizeIterator<Item = Row<'a>>) -> Result<Vec<Region>> {
        let count = rows.len();
        let input = self.model.encode_batch(rows)?;
        let profile = &self.model.profile;
        self.kernel
            .score(&input, count)?
            .chunks_exact(profile.schema.outputs())
            .map(|logits| self.region(metrics::decode(profile, logits)))
            .collect()
    }

    /// Write intervals or ascending class sets, without requiring labels.
    pub fn predict_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        storage::atomic(output, false, |file| {
            let mut writer = csv::Writer::from_writer(file);
            let profile = &self.model.profile;
            writer.write_record(if profile.schema.task.is_classification() {
                ["prediction", "set_size", "classes"]
            } else {
                ["prediction", "lower", "upper"]
            })?;
            let rows = data::batches(input, profile, false, batch_size, |batch| {
                let raw = self.kernel.score(&batch.x, batch.y.len())?;
                for logits in raw.chunks_exact(profile.schema.outputs()) {
                    match self.region(metrics::decode(profile, logits))? {
                        Region::Interval {
                            prediction,
                            lower,
                            upper,
                        } => writer.serialize((prediction, lower, upper))?,
                        Region::Classes {
                            prediction,
                            classes,
                        } => writer.serialize((
                            prediction,
                            classes.len(),
                            serde_json::to_string(&classes)?,
                        ))?,
                    }
                }
                Ok(())
            })?;
            writer.flush()?;
            Ok(rows)
        })
    }

    /// Check actual coverage on a fresh labeled set. An exact copy of the
    /// calibration CSV is rejected, even if the file has been renamed.
    pub fn evaluate(&self, path: &Path, batch_size: usize) -> Result<Coverage> {
        let profile = &self.model.profile;
        let (mut covered, mut size, mut empty) = (0_u64, 0., 0_u64);
        let split = data::scan_batches(path, profile, batch_size, |batch| {
            let raw = self.kernel.score(&batch.x, batch.y.len())?;
            for (logits, &y) in raw.chunks_exact(profile.schema.outputs()).zip(&batch.y) {
                let hit = match self.region(metrics::decode(profile, logits))? {
                    Region::Interval { lower, upper, .. } => {
                        size += upper - lower;
                        (lower..=upper).contains(&f64::from(y))
                    }
                    Region::Classes { classes, .. } => {
                        size += classes.len() as f64;
                        empty += u64::from(classes.is_empty());
                        classes.contains(&(y as usize))
                    }
                };
                covered += u64::from(hit);
            }
            Ok(())
        })?;
        ensure!(
            split.sha256 != self.cutoff.parameters.calibration_sha256,
            "coverage evaluation needs a separate split from calibration"
        );
        ensure!(size.is_finite(), "non-finite total prediction width");
        let rows = split.rows;
        let classification = profile.schema.task.is_classification();
        let mean = size / rows as f64;
        Ok(Coverage {
            rows,
            covered,
            coverage: covered as f64 / rows as f64,
            target_coverage: f64::from(self.cutoff.coverage_percent()) / 100.,
            mean_width: (!classification).then_some(mean),
            mean_set_size: classification.then_some(mean),
            empty_sets: classification.then_some(empty),
        })
    }
}
