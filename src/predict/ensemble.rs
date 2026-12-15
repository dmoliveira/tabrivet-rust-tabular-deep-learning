//! Equal-weight means of decoded predictions from independent CPU fits.
use super::{
    Backend, Metrics, Prediction, Predictor, Profile, Row, Task, data, metrics, numeric, row,
    storage,
};
use crate::matrix::{CsrMatrix, DenseMatrix};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

enum Members {
    Resident(Vec<Predictor>),
    Streamed {
        profile: Box<Profile>,
        paths: Vec<PathBuf>,
    },
}

/// Average the predictions of independent fits of one tabular recipe.
///
/// All members must have the same fitted [`Profile`], including input
/// order, scales, vocabulary, knots, target and architecture. Use the same
/// training split, units and class meanings: a profile cannot verify those.
/// Each distinct bundle contributes once, in the order supplied.
///
/// Raw numbers and categories are encoded once per request. Members
/// share the encoded inputs, but compute their own hidden values.
/// Keep the ensemble between calls; it does not retain your input rows.
///
/// Regression uses original target units. Binary and multiclass models
/// contribute the probability of **every** class, not a vote or a logit.
/// Sums and division use `f64`. Ties prefer the lowest class ID; a single
/// member keeps its original prediction, including its logit-based label.
/// Ranking, quantile and Poisson models are unsupported.
///
/// ```no_run
/// use tabrivet::Ensemble;
/// let models = ["seed-42/best.safetensors", "seed-7/best.safetensors"];
/// let mean = Ensemble::load(&models)?;
/// let rows = [[Some(5.1), Some(3.5), None, Some(0.2)]];
/// let scores = mean.predict_batch(&rows)?;
/// assert_eq!(scores, Ensemble::stream(&models)?.predict_batch(&rows)?);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct Ensemble {
    members: Members,
    hashes: Vec<String>,
}

impl Ensemble {
    /// Verify and retain 1–256 distinct models on CPU. Reuse for repeated calls.
    pub fn load(paths: &[impl AsRef<Path>]) -> Result<Self> {
        Self::open(paths, false)
    }

    /// Verify the models one at a time, keeping only their paths, content
    /// digests and one shared profile. Reopen each model once **per batch**,
    /// rejecting changed content. This limits resident weights to one model
    /// at the expense of file I/O. Keep the files immutable while in use.
    pub fn stream(paths: &[impl AsRef<Path>]) -> Result<Self> {
        Self::open(paths, true)
    }

    fn open(paths: &[impl AsRef<Path>], stream: bool) -> Result<Self> {
        ensure!(
            (1..=256).contains(&paths.len()),
            "expected 1..256 ensemble members"
        );
        let mut models = Vec::new();
        let mut files = Vec::new();
        let mut hashes = Vec::with_capacity(paths.len());
        let mut profile = None;
        for (i, path) in paths.iter().enumerate() {
            let path = path.as_ref();
            let model = load_member(path, i)?;
            ensure!(
                matches!(
                    model.profile.schema.task,
                    Task::Regression | Task::Binary | Task::Multiclass
                ),
                "member {}: ensembles require point regression, binary or multiclass classification",
                i + 1
            );
            ensure!(
                profile.get_or_insert_with(|| model.profile.clone()) == model.profile(),
                "member {}: different fitted profile",
                i + 1
            );
            ensure!(
                !hashes.contains(&model.content_sha256),
                "member {}: duplicate model content",
                i + 1
            );
            hashes.push(model.content_sha256.clone());
            if stream {
                files.push(std::path::absolute(path)?);
            } else {
                models.push(model);
            }
        }
        let members = if stream {
            Members::Streamed {
                profile: Box::new(profile.expect("nonempty paths")),
                paths: files,
            }
        } else {
            Members::Resident(models)
        };
        Ok(Self { members, hashes })
    }

    /// The checked input and output contract shared by every member.
    pub fn profile(&self) -> &Profile {
        match &self.members {
            Members::Resident(models) => models[0].profile(),
            Members::Streamed { profile, .. } => profile,
        }
    }

    /// Verified content digests in accumulation order. Compare these with
    /// your saved training record before using an ensemble in production.
    pub fn member_sha256(&self) -> &[String] {
        &self.hashes
    }

    /// Predict a nonempty batch in `schema.features` order, using `None`
    /// for missing numbers. For categorical inputs use [`Self::predict_mixed_batch`].
    pub fn predict_batch(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<Prediction>> {
        if self.hashes.len() == 1 {
            return self.reduce(|model| model.predict_batch(rows));
        }
        self.predict_rows(rows.iter().map(|x| Row::new(x.as_ref(), &[])))
    }

    /// Predict a nonempty batch of borrowed rows in input order. Each
    /// [`Row`] follows `schema.features` and `schema.categorical` separately.
    /// Supply raw numbers and original strings even for ramps and hashing.
    ///
    /// ```no_run
    /// # fn example(models: &tabrivet::Ensemble) -> anyhow::Result<()> {
    /// use tabrivet::Row;
    /// // Recipe: features = ["length"], categorical = ["material"].
    /// let rows = [
    ///     Row::new(&[Some(3.5)], &[Some("oak")]),
    ///     Row::new(&[None], &[Some("beech")]),
    /// ];
    /// let predictions = models.predict_mixed_batch(&rows)?;
    /// assert_eq!(predictions.len(), rows.len());
    /// # Ok(()) }
    /// ```
    pub fn predict_mixed_batch(&self, rows: &[Row<'_>]) -> Result<Vec<Prediction>> {
        if self.hashes.len() == 1 {
            return self.reduce(|model| model.predict_mixed_batch(rows));
        }
        self.predict_rows(rows.iter().copied())
    }

    // Encode inside reduce: a streamed member must pass its digest check
    // before we touch the rows. All members share the fitted input layout.
    fn predict_rows<'a>(
        &self,
        mut rows: impl ExactSizeIterator<Item = Row<'a>>,
    ) -> Result<Vec<Prediction>> {
        let count = rows.len();
        if count == 1 && self.profile().inputs() <= row::MAX_COMPACT_INPUTS {
            let mut buffer = [0.; row::MAX_COMPACT_INPUTS];
            let input = &mut buffer[..self.profile().inputs()];
            return self.reduce(|model| {
                if let Some(row) = rows.next() {
                    model.encode(row, input, 1)?;
                }
                // Preserve the single-row kernel, including CPU LibTorch's
                // size-limited cache: rounding can decide a class label.
                let prediction = if let Some(single) = model.compact() {
                    model.predict_compact(single, input, 1.)?
                } else {
                    metrics::decode_at(model.profile(), &model.net.score(input, 1)?, 1.)
                };
                Ok(vec![prediction])
            });
        }

        let mut input = Vec::new();
        self.reduce(|model| {
            if input.is_empty() {
                input = model.encode_batch(rows.by_ref())?;
            }
            Ok(model.decode_batch(&model.net.score(&input, count)?, 1.))
        })
    }

    /// Score dense rows encoded with the shared [`Self::profile`].
    /// A matching matrix width alone cannot establish feature identity.
    pub fn predict_transformed(&self, inputs: &DenseMatrix) -> Result<Vec<Prediction>> {
        self.reduce(|model| model.predict_transformed(inputs))
    }

    /// Score CSR rows encoded with the shared [`Self::profile`] without densifying.
    pub fn predict_sparse(&self, inputs: &CsrMatrix) -> Result<Vec<Prediction>> {
        self.reduce(|model| model.predict_sparse(inputs))
    }

    /// Write a new prediction CSV in input order, encoding each batch only
    /// once. Publish the file only after all rows and all members succeed.
    pub fn predict_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        storage::atomic(output, false, |file| {
            let mut writer = numeric::NumericWriter::new(file, &self.profile().schema)?;
            let rows = self.csv(input, batch_size, false, |_, prediction| {
                writer.prediction(prediction)
            })?;
            writer.finish()?;
            Ok(rows)
        })
    }

    /// Score the mean prediction on each labeled row. Classifier log loss
    /// uses the averaged `f64` probability, floored at `1e-15` for the log.
    pub fn evaluate(&self, input: &Path, batch_size: usize) -> Result<Metrics> {
        let schema = &self.profile().schema;
        let mut stats = if schema.task.is_classification() {
            metrics::Reducer::classifier(schema.classes.unwrap_or(2))
        } else {
            metrics::Reducer::default()
        };
        self.csv(input, batch_size, true, |actual, prediction| {
            stats.add_mean(actual, prediction);
            Ok(())
        })?;
        stats.finish()
    }

    fn csv(
        &self,
        input: &Path,
        size: usize,
        labeled: bool,
        mut emit: impl FnMut(f32, &Prediction) -> Result<()>,
    ) -> Result<u64> {
        data::batches(input, self.profile(), labeled, size, |batch| {
            let means = self.reduce(|m| Ok(m.decode_batch(&m.net.logits(batch)?, 1.)))?;
            for (&actual, prediction) in batch.y.iter().zip(&means) {
                emit(actual, prediction)?;
            }
            Ok(())
        })
    }

    // Use the first member's output as the accumulator. Never keep one
    // prediction matrix per member or reload a model before dropping its predecessor.
    fn reduce(
        &self,
        mut predict: impl FnMut(&Predictor) -> Result<Vec<Prediction>>,
    ) -> Result<Vec<Prediction>> {
        let mut sums = Vec::new();
        for (i, hash) in self.hashes.iter().enumerate() {
            let loaded;
            let model = match &self.members {
                Members::Resident(models) => &models[i],
                Members::Streamed { paths, .. } => {
                    loaded = load_member(&paths[i], i)?;
                    ensure!(
                        loaded.content_sha256() == hash,
                        "member {}: content changed",
                        i + 1
                    );
                    &loaded
                }
            };
            let values = predict(model).with_context(|| format!("scoring member {}", i + 1))?;
            if i == 0 {
                sums = values;
            } else {
                ensure!(sums.len() == values.len(), "different ensemble row counts");
                for (sum, value) in sums.iter_mut().zip(values) {
                    add(sum, value)?;
                }
            }
        }
        let n = self.hashes.len();
        for sum in &mut sums {
            finish(sum, n as f64)?;
        }
        Ok(sums)
    }
}

fn load_member(path: &Path, i: usize) -> Result<Predictor> {
    Predictor::load(path, Backend::Cpu)
        .with_context(|| format!("loading member {}: {}", i + 1, path.display()))
}

fn add(sum: &mut Prediction, value: Prediction) -> Result<()> {
    match (sum, value) {
        (Prediction::Regression { prediction: a }, Prediction::Regression { prediction: b }) => {
            *a += b
        }
        (
            Prediction::Classification {
                probabilities: a, ..
            },
            Prediction::Classification {
                probabilities: b, ..
            },
        ) => {
            ensure!(a.len() == b.len(), "different ensemble class counts");
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        _ => anyhow::bail!("incompatible ensemble predictions"),
    }
    Ok(())
}

fn finish(sum: &mut Prediction, n: f64) -> Result<()> {
    match sum {
        Prediction::Regression { prediction } => {
            *prediction /= n;
            ensure!(prediction.is_finite(), "non-finite ensemble prediction");
        }
        Prediction::Classification {
            probabilities,
            prediction,
        } => {
            if n == 1. {
                // A nonzero logit can still yield exactly equal rounded probabilities.
                return Ok(());
            }
            let mut mass = 0.;
            for p in probabilities.iter_mut() {
                *p /= n;
                ensure!((0.0..=1.0).contains(p), "invalid mean probability");
                mass += *p;
            }
            ensure!((mass - 1.).abs() <= 1e-12, "invalid mean probability mass");
            *prediction = metrics::best_class(probabilities);
        }
        Prediction::Ranking { .. } => anyhow::bail!("ranking ensembles are not supported"),
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_three_predictions_keep_the_squared_error_identity() -> Result<()> {
    let output = std::process::Command::new("lean")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Ensemble.lean"])
        .output()?;
    ensure!(
        output.status.success(),
        "Lean failed: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let text = std::str::from_utf8(&output.stdout)?;
    ensure!(text.lines().count() == 3, "incomplete ensemble fixture");
    for row in text.lines() {
        let values = row
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        let [a, b, c, y, error9, disagreement] = values[..] else {
            anyhow::bail!("malformed ensemble fixture");
        };
        let scalar = |prediction| Prediction::Regression { prediction };
        let mut mean = scalar(a);
        add(&mut mean, scalar(b))?;
        add(&mut mean, scalar(c))?;
        finish(&mut mean, 3.)?;
        let Prediction::Regression { prediction } = mean else {
            unreachable!()
        };
        assert!((9. * (prediction - y).powi(2) - error9).abs() < 1e-12);
        let squared = [a, b, c].map(|x| (x - y).powi(2));
        assert_eq!(3. * squared.iter().sum::<f64>() - error9, disagreement);
    }
    Ok(())
}
