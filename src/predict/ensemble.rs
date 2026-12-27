//! Equal-weight means of decoded predictions from independent CPU fits.
mod classification;
mod shortlist;

use super::{
    Backend, Metrics, Prediction, Predictor, Profile, Row, Task, data, metrics, numeric, rank,
    ranking, row, storage,
};
use crate::matrix::{CsrMatrix, DenseMatrix};
use anyhow::{Context, Result, ensure};
use classification::ClassBatch;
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
/// Regression averages unscaled model outputs. A `log1p` inverse or a
/// known starting value is applied once to the mean. Binary and multiclass models
/// contribute the probability of **every** class, not a vote or a logit.
/// Sums and division use `f64`. Ties prefer the lowest class ID; a single
/// member keeps its original prediction, including its logit-based label.
/// Ranking averages raw scores for each candidate **before** ordering a
/// query. Use comparable model scales: a member with larger score differences
/// has more influence. Quantile and Poisson models are unsupported.
///
/// For classifier CSVs, reports and [class shortlists](Self::top_classes)
/// with multiple members, allow `8 × batch_size × classes` bytes for sums,
/// in addition to the encoded input, model, activations, logits and any
/// report state. Lower the batch size to reduce this buffer. [`Self::stream`]
/// limits resident weights and still uses the same batch workspace.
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
                model.profile.model.shared_members == 1,
                "member {}: use Predictor directly for a shared ensemble",
                i + 1
            );
            ensure!(
                matches!(
                    model.profile.schema.task,
                    Task::Regression | Task::Binary | Task::Multiclass | Task::Ranking
                ),
                "member {}: ensembles require point regression, classification or ranking",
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

    /// Borrow the models from [`Self::load`] in accumulation order, for
    /// example to inspect individual predictions or encode rows using
    /// `members[0].transform_batch(rows)`. [`Self::stream`] returns `None`.
    pub fn resident_members(&self) -> Option<&[Predictor]> {
        match &self.members {
            Members::Resident(models) => Some(models),
            Members::Streamed { .. } => None,
        }
    }

    /// Prepare a reusable top-k session for ranking one query at a time.
    /// Requires resident rankers from [`Self::load`] and `k` in 1–65,536.
    /// For streamed models use [`Self::recommend_csv`] or the batch APIs.
    ///
    /// Each candidate is scored by all members before selection. Scores
    /// are averaged in `f64` in member order. One caller reuses one row of
    /// scratch space and at most `k` results, independent of query length.
    /// Uses the serial packed Rust CPU kernel, like [`Predictor::rank_session`].
    /// With `torch`, overlapping sessions share packed weights; LibTorch
    /// batch operations can round close scores differently.
    ///
    /// ```no_run
    /// # fn example(models: &tabrivet::Ensemble) -> anyhow::Result<()> {
    /// use tabrivet::Row;
    /// // A ranker with two numeric features and no categories.
    /// let mut session = models.rank_session(1)?;
    /// let ids = ["tea", "coffee"];
    /// let rows = [
    ///     Row::new(&[Some(2.), Some(0.8)], &[]),
    ///     Row::new(&[None, Some(0.5)], &[]),
    /// ];
    /// let best = session.rank(&rows)?[0];
    /// println!("{} · mean score {}", ids[best.index], best.score);
    /// # Ok(()) }
    /// ```
    pub fn rank_session(&self, k: usize) -> Result<rank::EnsembleRankSession<'_>> {
        let models = self
            .resident_members()
            .context("rank_session requires resident models; use Ensemble::load")?;
        rank::EnsembleRankSession::new(models, k)
    }

    /// Predict a nonempty batch in `schema.features` order, using `None`
    /// for missing numbers. For categorical inputs use [`Self::predict_mixed_batch`].
    pub fn predict_batch(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<Prediction>> {
        let values = if self.hashes.len() == 1 {
            self.reduce(|model| model.predict_rows_unscaled(rows))?
        } else {
            self.predict_rows(rows.iter().map(|x| Row::new(x.as_ref(), &[])))?
        };
        self.profile().outputs_in_target_units(values)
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
        self.profile()
            .outputs_in_target_units(self.mixed_means(rows)?)
    }

    /// Average corrections from all members, then add each row's starting value.
    pub fn predict_with_offsets(&self, rows: &[(Row<'_>, f64)]) -> Result<Vec<Prediction>> {
        self.profile()
            .offset_batch(rows, |inputs| self.mixed_means(inputs))
    }

    fn mixed_means(&self, rows: &[Row<'_>]) -> Result<Vec<Prediction>> {
        if self.hashes.len() == 1 {
            return self.reduce(|model| model.predict_batch_at(rows, 1.));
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
        let values = self.reduce(|model| model.predict_transformed_at(inputs, 1.))?;
        self.profile().outputs_in_target_units(values)
    }

    /// Score CSR rows encoded with the shared [`Self::profile`] without densifying.
    pub fn predict_sparse(&self, inputs: &CsrMatrix) -> Result<Vec<Prediction>> {
        let values = self.reduce(|model| model.predict_sparse_at(inputs, 1.))?;
        self.profile().outputs_in_target_units(values)
    }

    /// Write a new prediction CSV in input order, encoding each batch only
    /// once. Publish the file only after all rows and all members succeed.
    /// For a ranker the `score` column is the mean raw score in `f64`.
    pub fn predict_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        storage::atomic(output, false, |file| {
            let mut writer = numeric::NumericWriter::new(file, &self.profile().schema)?;
            let mut classes = ClassBatch::default();
            let rows = data::batches(input, self.profile(), false, batch_size, |batch| {
                if self.profile().schema.task.is_classification() {
                    classes.score(self, batch, |_, row| {
                        writer.class(row.best, row.probabilities)
                    })
                } else {
                    for score in self.scores(batch)? {
                        writer.scalar(score)?;
                    }
                    Ok(())
                }
            })?;
            writer.finish()?;
            Ok(rows)
        })
    }

    /// Score the mean prediction on each labeled row. Classifier log loss
    /// uses the averaged `f64` probability, floored at `1e-15` for the log.
    /// For rankers this reports NDCG and MRR at 10 on the combined ordering.
    pub fn evaluate(&self, input: &Path, batch_size: usize) -> Result<Metrics> {
        let schema = &self.profile().schema;
        if schema.task == Task::Ranking {
            return Ok(self.ranking_report(input, batch_size, &[10])?.metrics);
        }
        let mut stats = if schema.task.is_classification() {
            metrics::Reducer::classifier(schema.classes.unwrap_or(2))
        } else {
            metrics::Reducer::default()
        };
        let mut classes = ClassBatch::default();
        data::batches(input, self.profile(), true, batch_size, |batch| {
            if schema.task.is_classification() {
                classes.score(self, batch, |i, row| {
                    stats.add_probabilities(batch.y[i] as usize, row.best, row.probabilities);
                    Ok(())
                })
            } else {
                for (i, prediction) in self.scores(batch)?.into_iter().enumerate() {
                    stats.add_regression(batch.actual(i), prediction);
                }
                Ok(())
            }
        })?;
        stats.finish()
    }

    /// Evaluate the combined list at several cutoffs in one labeled CSV pass.
    /// Keep queries sorted. A query may span batches. Earlier candidates win
    /// exact ties and groups without positive gain do not enter the means.
    ///
    /// ```no_run
    /// # fn example(paths: &[&str]) -> anyhow::Result<()> {
    /// use std::path::Path;
    /// let models = tabrivet::Ensemble::load(paths)?;
    /// let csv = Path::new("examples/restaurants/validation.csv");
    /// let report = models.ranking_report(csv, 512, &[1, 3, 10])?;
    /// println!("MAP@3: {}", report.at_k[1].map);
    /// models.recommend_csv(csv, Path::new("top.csv"), 512, "diner", "venue", 3)?;
    /// # Ok(()) }
    /// ```
    pub fn ranking_report(
        &self,
        input: &Path,
        batch_size: usize,
        cutoffs: &[usize],
    ) -> Result<ranking::RankingReport> {
        rank::report(self.profile(), input, batch_size, cutoffs, |batch| {
            self.scores(batch)
        })
    }

    /// Write up to `k` items for each sorted group, in descending order of
    /// mean ranking score, regression prediction or probability of class 1.
    /// Ties keep input order. No target column is required. As with
    /// [`Predictor::recommend_csv`], the output must be a new file.
    pub fn recommend_csv(
        &self,
        input: &Path,
        output: &Path,
        batch_size: usize,
        group: &str,
        item: &str,
        k: usize,
    ) -> Result<u64> {
        rank::recommend(
            self.profile(),
            input,
            output,
            batch_size,
            (group, item),
            k,
            |batch| self.scores(batch),
        )
    }

    // One scalar per row, not a Vec<Prediction> for each network. Decoding
    // precedes averaging for probabilities and restored regression values.
    fn scores(&self, batch: &data::Batch) -> Result<Vec<f64>> {
        let profile = self.profile();
        let mut sums = Vec::with_capacity(batch.y.len());
        let mut p = Vec::new();
        self.visit(|i, model| {
            let raw = model.net.logits(batch)?;
            ensure!(raw.len() == batch.y.len(), "expected one logit per row");
            let values = raw.into_iter().map(|z| match profile.schema.task {
                Task::Binary => {
                    metrics::softmax_into(&[z], 1., &mut p);
                    p[1]
                }
                task => metrics::scalar(task, profile.target, z),
            });
            if i == 0 {
                sums.extend(values);
            } else {
                for (sum, value) in sums.iter_mut().zip(values) {
                    *sum += value;
                }
            }
            Ok(())
        })?;
        for (i, score) in sums.iter_mut().enumerate() {
            *score /= self.hashes.len() as f64;
            *score = profile.schema.restore_output(*score, batch.initial(i))?;
            ensure!(score.is_finite(), "non-finite ensemble prediction");
        }
        Ok(sums)
    }

    // Drop a streamed member before opening the next one, even for a batch
    // in the middle of a query. Every path rechecks its original digest.
    fn visit(&self, mut score: impl FnMut(usize, &Predictor) -> Result<()>) -> Result<()> {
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
            score(i, model).with_context(|| format!("scoring member {}", i + 1))?;
        }
        Ok(())
    }

    // Use the first member's output as the accumulator. Keep model units
    // until the caller applies the inverse or the row's offset.
    fn reduce(
        &self,
        mut predict: impl FnMut(&Predictor) -> Result<Vec<Prediction>>,
    ) -> Result<Vec<Prediction>> {
        let mut sums = Vec::new();
        self.visit(|i, model| {
            let values = predict(model)?;
            if i == 0 {
                sums = values;
            } else {
                ensure!(sums.len() == values.len(), "different ensemble row counts");
                for (sum, value) in sums.iter_mut().zip(values) {
                    add(sum, value)?;
                }
            }
            Ok(())
        })?;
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
        (Prediction::Regression { prediction: a }, Prediction::Regression { prediction: b })
        | (Prediction::Ranking { score: a }, Prediction::Ranking { score: b }) => *a += b,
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

pub(super) fn finish(sum: &mut Prediction, n: f64) -> Result<()> {
    match sum {
        Prediction::Regression { prediction } | Prediction::Ranking { score: prediction } => {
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
            *prediction = finish_class(probabilities, n)?;
        }
    }
    Ok(())
}

// Per-row reduction for both independent fits and shared heads. Overwrite
// every class on member zero, including after an interrupted previous row.
pub(super) fn accumulate_classes(
    sums: &mut [f64],
    weights: &mut [f64],
    logits: &[f32],
    member: usize,
) {
    let mut dest = weights.iter_mut();
    let (_, _, sum) = metrics::class_stats(logits, 1., |w| {
        *dest.next().expect("one weight per class") = w;
    });
    for (value, &w) in sums.iter_mut().zip(weights.iter()) {
        let q = w / sum;
        if member == 0 {
            *value = q;
        } else {
            *value += q;
        }
    }
}

pub(super) fn finish_class(probabilities: &mut [f64], n: f64) -> Result<usize> {
    let mut mass = 0.;
    for p in probabilities.iter_mut() {
        *p /= n;
        ensure!((0.0..=1.0).contains(p), "invalid mean probability");
        mass += *p;
    }
    ensure!((mass - 1.).abs() <= 1e-12, "invalid mean probability mass");
    Ok(metrics::best_class(probabilities))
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
