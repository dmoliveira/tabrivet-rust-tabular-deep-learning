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
    // Omit for the original single-model format, including in the digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    upper_model_sha256: Option<String>,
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
        hash.update(if self.version == 1 {
            b"tabrivet-calibration-v1\0"
        } else {
            b"tabrivet-calibration-v2\0"
        });
        hash.update(serde_json::to_vec(self)?);
        Ok(hex::encode(hash.finalize()))
    }
}

/// A checksummed calibration file bound to one exact model or quantile pair.
/// Create it with [`Predictor::calibrate`] or [`Predictor::calibrate_quantiles`].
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

    /// Absolute residual radius, quantile band expansion, or maximum `1 - probability`.
    pub fn threshold(&self) -> f64 {
        self.parameters.threshold
    }

    /// Whether applying this cutoff requires a second quantile model.
    pub fn is_paired(&self) -> bool {
        self.parameters.upper_model_sha256.is_some()
    }

    fn validate(&self) -> Result<()> {
        let p = &self.parameters;
        ensure!(
            match p.version {
                1 => !self.is_paired() && p.task != Task::Ranking,
                2 => self.is_paired() && p.task == Task::Quantile,
                _ => false,
            },
            "unsupported calibration format or task"
        );
        ensure!(
            selection::index(p.rows, p.coverage_percent).is_some_and(|i| i + 1 == p.rank)
                && p.threshold.is_finite()
                && p.threshold >= 0.
                && (!p.task.is_classification() || p.threshold <= 1.)
                && [&p.model_sha256, &p.calibration_sha256]
                    .into_iter()
                    .chain(&p.upper_model_sha256)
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
    engines: Engines<'a>,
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

// Both quantile models see exactly the same encoded rows. Require the
// training transforms and input order to match, but allow different networks.
struct Engines<'a> {
    first: Kernel<'a>,
    upper: Option<(&'a Predictor, Kernel<'a>)>,
}

impl<'a> Engines<'a> {
    fn new(model: &'a Predictor, upper: Option<&'a Predictor>) -> Result<Self> {
        let upper = if let Some(other) = upper {
            let (a, b) = (&model.profile, &other.profile);
            ensure!(
                a.schema.task == Task::Quantile
                    && b.schema.task == Task::Quantile
                    && a.schema.quantile < b.schema.quantile,
                "expected quantile models in strictly increasing quantile order"
            );
            let mut schema = a.schema.clone();
            schema.quantile = b.schema.quantile;
            ensure!(
                schema == b.schema
                    && a.columns == b.columns
                    && a.vocabularies == b.vocabularies
                    && a.target == b.target,
                "quantile pair requires matching features, target and fitted preprocessing"
            );
            Some((other, Kernel::new(other)?))
        } else {
            None
        };
        Ok(Self {
            first: Kernel::new(model)?,
            upper,
        })
    }

    fn score(&self, x: &[f32], rows: usize) -> Result<Outputs> {
        let upper = if let Some((model, kernel)) = &self.upper {
            model.profile.validate_batch(rows)?;
            Some(kernel.score(x, rows)?)
        } else {
            None
        };
        Ok(Outputs {
            first: self.first.score(x, rows)?,
            upper,
        })
    }
}

struct Outputs {
    first: Vec<f32>,
    upper: Option<Vec<f32>>,
}

impl Outputs {
    fn predictions<'a>(
        &'a self,
        profile: &'a data::Profile,
    ) -> impl Iterator<Item = (Prediction, Option<f64>)> + 'a {
        self.first
            .chunks_exact(profile.schema.outputs())
            .enumerate()
            .map(|(i, row)| {
                let second = self.upper.as_ref().map(|v| profile.target.restore(v[i]));
                (metrics::decode(profile, row), second)
            })
    }
}

/// Sort crossed estimates before calibration and prediction. With one
/// model this is a point, and the expansion score is its absolute error.
fn band(first: f64, upper: Option<f64>) -> Result<(f64, f64)> {
    let second = upper.unwrap_or(first);
    ensure!(
        first.is_finite() && second.is_finite(),
        "non-finite interval estimate"
    );
    Ok((first.min(second), first.max(second)))
}

fn expansion(first: f64, upper: Option<f64>, y: f64) -> Result<f64> {
    let (lo, hi) = band(first, upper)?;
    Ok((lo - y).max(y - hi).max(0.))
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
        self.calibrate_models(None, path, batch_size, coverage_percent)
    }

    /// Calibrate an adaptive interval from two increasing quantile levels.
    /// Use the lower model as `self`. Crossed predictions are sorted per
    /// row and calibration can expand the band, never shrink it.
    pub fn calibrate_quantiles(
        &self,
        upper: &Predictor,
        path: &Path,
        batch_size: usize,
        coverage_percent: u8,
    ) -> Result<Calibration> {
        self.calibrate_models(Some(upper), path, batch_size, coverage_percent)
    }

    fn calibrate_models(
        &self,
        upper: Option<&Predictor>,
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
        let engines = Engines::new(self, upper)?;
        let mut scores = selection::Scores::default();
        let split = data::scan_batches(path, &self.profile, batch_size, |batch| {
            let raw = engines.score(&batch.x, batch.y.len())?;
            for ((point, second), &y) in raw.predictions(&self.profile).zip(&batch.y) {
                let score = match point {
                    Prediction::Regression { prediction } => {
                        expansion(prediction, second, f64::from(y))?
                    }
                    Prediction::Classification { probabilities, .. } => {
                        1. - probabilities[y as usize]
                    }
                    Prediction::Ranking { .. } => unreachable!(),
                };
                scores.push(score)?;
            }
            Ok(())
        })?;
        for inputs in self
            .checkpoint_inputs
            .iter()
            .chain(upper.and_then(|m| m.checkpoint_inputs.as_ref()))
        {
            ensure!(
                split.sha256 != inputs.train.sha256 && split.sha256 != inputs.validation.sha256,
                "calibration requires a separate split from training and validation"
            );
        }
        let index = selection::index(split.rows, coverage_percent)
            .context("too few calibration rows for a finite cutoff; add rows or lower coverage")?;
        let parameters = Parameters {
            version: if upper.is_some() { 2 } else { 1 },
            task,
            model_sha256: self.content_sha256.clone(),
            upper_model_sha256: upper.map(|m| m.content_sha256.clone()),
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
        self.bind(None, cutoff)
    }

    /// Apply a paired cutoff to the same two models in lower, upper order.
    /// The reported point is the midpoint of the two raw quantile estimates.
    pub fn calibrated_quantiles<'a>(
        &'a self,
        upper: &'a Predictor,
        cutoff: &'a Calibration,
    ) -> Result<Calibrated<'a>> {
        self.bind(Some(upper), cutoff)
    }

    fn bind<'a>(
        &'a self,
        upper: Option<&'a Predictor>,
        cutoff: &'a Calibration,
    ) -> Result<Calibrated<'a>> {
        cutoff.validate()?;
        ensure!(
            upper.is_some() == cutoff.is_paired(),
            "upper model required only for a paired quantile calibration"
        );
        ensure!(
            self.content_sha256 == cutoff.parameters.model_sha256
                && upper.map(Predictor::content_sha256)
                    == cutoff.parameters.upper_model_sha256.as_deref()
                && self.profile.schema.task == cutoff.parameters.task,
            "calibration belongs to a different model"
        );
        Ok(Calibrated {
            model: self,
            cutoff,
            engines: Engines::new(self, upper)?,
        })
    }
}

impl Calibrated<'_> {
    fn region(&self, point: Prediction, second: Option<f64>) -> Result<Region> {
        let threshold = self.cutoff.threshold();
        match point {
            Prediction::Regression { prediction } => {
                let (lo, hi) = band(prediction, second)?;
                let lower = if self.cutoff.parameters.task == Task::Poisson {
                    (lo - threshold).max(0.)
                } else {
                    lo - threshold
                };
                let upper = hi + threshold;
                ensure!(
                    lower.is_finite() && upper.is_finite(),
                    "non-finite prediction interval"
                );
                Ok(Region::Interval {
                    prediction: if second.is_some() {
                        lo.midpoint(hi)
                    } else {
                        prediction
                    },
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
        if self.engines.upper.is_none() && matches!(self.engines.first, Kernel::Native(_)) {
            return self.region(self.model.predict_mixed(values, categories)?, None);
        }
        let input = self
            .model
            .encode_batch([Row::new(values, categories)].into_iter())?;
        let raw = self.engines.score(&input, 1)?;
        let (point, second) = raw
            .predictions(&self.model.profile)
            .next()
            .context("missing prediction")?;
        self.region(point, second)
    }

    /// Predict a batch of regions in input order.
    pub fn predict_mixed_batch(&self, rows: &[Row<'_>]) -> Result<Vec<Region>> {
        self.regions(rows.iter().copied())
    }

    fn regions<'a>(&self, rows: impl ExactSizeIterator<Item = Row<'a>>) -> Result<Vec<Region>> {
        let count = rows.len();
        let input = self.model.encode_batch(rows)?;
        let profile = &self.model.profile;
        self.engines
            .score(&input, count)?
            .predictions(profile)
            .map(|(point, second)| self.region(point, second))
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
                let raw = self.engines.score(&batch.x, batch.y.len())?;
                for (point, second) in raw.predictions(profile) {
                    match self.region(point, second)? {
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
            let raw = self.engines.score(&batch.x, batch.y.len())?;
            for ((point, second), &y) in raw.predictions(profile).zip(&batch.y) {
                let hit = match self.region(point, second)? {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_band_expansion_matches_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Bands.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 729, "incomplete interval fixture");
        for line in text.lines() {
            let mut fields = line.split_ascii_whitespace();
            let a = fields.next().context("first estimate")?.parse()?;
            let b = fields.next().context("second estimate")?.parse()?;
            let y = fields.next().context("label")?.parse()?;
            let r: f64 = fields.next().context("radius")?.parse()?;
            assert_eq!(expansion(a, Some(b), y)?, r);
            let (lo, hi) = band(a, Some(b))?;
            assert!((lo - r..=hi + r).contains(&y));
            if r > 0. {
                assert!(!(lo - r + 1.0..=hi + r - 1.0).contains(&y));
            }
        }
        Ok(())
    }
}
