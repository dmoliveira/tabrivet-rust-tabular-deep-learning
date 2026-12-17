//! Fixed-size classifier shortlists. Rank raw logits or mean
//! probabilities, retaining the full distribution's probabilities.
mod session;
pub use session::ClassSession;

use super::{Embeddings, Predictor, Profile, Row, data, metrics, storage};
#[cfg(not(feature = "torch"))]
use super::{
    row::{Features, Inputs},
    shared::{scale_mean, serial::Scorer},
};
#[cfg(not(feature = "torch"))]
use crate::config::MAX_CLASSES;
use crate::matrix::{CsrMatrix, DenseMatrix};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{fs::File, path::Path};

/// One label in a classifier's ranked output.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ClassScore {
    pub class: usize,
    pub probability: f64,
}

#[derive(Default)]
struct Shortlist {
    order: Vec<usize>,
    weights: Vec<f64>,
    result: Vec<ClassScore>,
}

fn rank<T: PartialOrd>(order: &mut [usize], scores: &[T], k: usize) {
    for (i, slot) in order.iter_mut().enumerate() {
        *slot = i;
    }
    let cmp = |&a: &usize, &b: &usize| metrics::class_order(scores, a, b);
    if k < scores.len() {
        order.select_nth_unstable_by(k, cmp);
    }
    order[..k].sort_unstable_by(cmp);
}

// The decoder already knows the winner, even when softmax rounded two
// probabilities to the same value. Only longer lists need a selection.
pub(super) fn prefix<'a>(
    indices: &'a mut [usize],
    scores: &[impl PartialOrd],
    best: usize,
    k: usize,
) -> &'a [usize] {
    if k == 1 {
        indices[0] = best;
    } else {
        rank(&mut indices[..scores.len()], scores, k);
    }
    &indices[..k]
}

pub(super) fn entries<'a>(
    order: &'a [usize],
    probabilities: &'a [f64],
) -> impl ExactSizeIterator<Item = ClassScore> + 'a {
    order.iter().map(|&class| ClassScore {
        class,
        probability: probabilities[class],
    })
}

// Reserve only the returned k entries. Scratch for all classes belongs
// to this request, including when a caller asks for a single class.
#[cfg(not(feature = "torch"))]
fn shared_top(
    classes: usize,
    k: usize,
    scale: f64,
) -> impl FnMut(&mut Scorer<'_>, Features<'_>) -> Result<Vec<ClassScore>> {
    let mut probabilities = [0.; MAX_CLASSES];
    let mut indices = [0; MAX_CLASSES];
    move |scorer, input| {
        let p = &mut probabilities[..classes];
        let best = scorer.classes(input, p)?;
        let order = prefix(&mut indices, p, best, k);
        scale_mean(p, scale);
        Ok(entries(order, p).collect())
    }
}

impl Shortlist {
    #[cfg(not(feature = "torch"))]
    fn mean(&mut self, value: &mut metrics::Prediction, k: usize, scale: f64) -> &[ClassScore] {
        let metrics::Prediction::Classification {
            prediction,
            probabilities,
        } = value
        else {
            unreachable!("checked classification task")
        };
        self.select_mean(probabilities, *prediction, k, scale)
    }

    fn select_mean(
        &mut self,
        probabilities: &mut [f64],
        best: usize,
        k: usize,
        scale: f64,
    ) -> &[ClassScore] {
        self.order
            .resize(if k == 1 { 1 } else { probabilities.len() }, 0);
        let order = prefix(&mut self.order, probabilities, best, k);
        #[cfg(not(feature = "torch"))]
        scale_mean(probabilities, scale);
        #[cfg(feature = "torch")]
        debug_assert_eq!(scale, 1.);
        self.result.clear();
        self.result.extend(entries(order, probabilities));
        &self.result
    }

    fn rank<T: PartialOrd>(&mut self, scores: &[T], k: usize) {
        self.order.resize(scores.len(), 0);
        rank(&mut self.order, scores, k);
    }

    fn select(&mut self, logits: &[f32], k: usize, scale: f64) -> &[ClassScore] {
        self.result.clear();
        if k == 1 {
            let (class, _, sum) = metrics::class_stats(logits, scale, |_| {});
            self.result.push(ClassScore {
                class,
                probability: 1. / sum,
            });
            return &self.result;
        }
        let mut binary = [0.; 2];
        let scores = metrics::class_logits(logits, &mut binary);
        self.weights.clear();
        let (_, _, sum) = metrics::class_stats(scores, scale, |w| self.weights.push(w));
        self.rank(scores, k);
        self.result
            .extend(self.order[..k].iter().map(|&class| ClassScore {
                class,
                probability: self.weights[class] / sum,
            }));
        &self.result
    }
}

impl Profile {
    pub(super) fn check_classes(&self, k: usize) -> Result<()> {
        let schema = &self.schema;
        ensure!(
            schema.task.is_classification(),
            "class shortlists require a classifier"
        );
        let classes = schema.classes.unwrap_or(2);
        ensure!(
            (1..=classes).contains(&k),
            "top-k must be 1..{classes} for this classifier"
        );
        Ok(())
    }
}

pub(super) fn write_csv(
    profile: &Profile,
    input: &Path,
    output: &Path,
    batch_size: usize,
    k: usize,
    mut write: impl FnMut(&data::Batch, &mut csv::Writer<&mut File>) -> Result<()>,
) -> Result<u64> {
    profile.check_classes(k)?;
    storage::atomic(output, false, |file| {
        let mut writer = csv::WriterBuilder::new()
            .has_headers(false)
            .from_writer(file);
        writer.write_record(
            (1..=k).flat_map(|i| [format!("class_rank_{i}"), format!("probability_rank_{i}")]),
        )?;
        let rows = data::batches(input, profile, false, batch_size, |batch| {
            write(batch, &mut writer)
        })?;
        writer.flush()?;
        Ok(rows)
    })
}

impl Predictor {
    /// Return the `k` most likely classes, highest first. Tied logits (or
    /// tied mean probabilities for shared models) favor smaller IDs. The
    /// probabilities sum to at most one for a partial list.
    pub fn top_classes(&self, row: Row<'_>, k: usize) -> Result<Vec<ClassScore>> {
        self.top_classes_at(row, k, 1.)
    }

    pub(super) fn top_classes_at(
        &self,
        row: Row<'_>,
        k: usize,
        scale: f64,
    ) -> Result<Vec<ClassScore>> {
        self.profile.check_classes(k)?;
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return self.shared_one(
                row,
                shared_top(self.profile.schema.classes.unwrap_or(2), k, scale),
            );
        }
        let inputs = self.encode_batch(std::iter::once(row))?;
        let logits = self.net.score(&inputs, 1)?;
        let mut list = Shortlist::default();
        list.select(&logits, k, scale);
        Ok(list.result)
    }

    /// One ranked shortlist per row, in input order, with a single batched
    /// forward pass. Accepts numeric, categorical and mixed rows.
    pub fn top_classes_batch(&self, rows: &[Row<'_>], k: usize) -> Result<Vec<Vec<ClassScore>>> {
        self.top_classes_batch_at(rows, k, 1.)
    }

    pub(super) fn top_classes_batch_at(
        &self,
        rows: &[Row<'_>],
        k: usize,
        scale: f64,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.profile.check_classes(k)?;
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            if self.net.pool_for(rows.len()).is_none() {
                return self.serial_rows(
                    rows.iter().copied(),
                    shared_top(self.profile.schema.classes.unwrap_or(2), k, scale),
                );
            }
            return Ok(Self::mean_lists(self.predict_mixed_batch(rows)?, k, scale));
        }
        let inputs = self.encode_batch(rows.iter().copied())?;
        let logits = self.net.score(&inputs, rows.len())?;
        Ok(self.shortlists(&logits, k, scale))
    }

    /// Rank classes for dense rows already encoded by [`Self::transform_batch`].
    /// The same fitted layout and batch limits as [`Self::predict_transformed`]
    /// apply. Each row returns exactly `k` entries, with probabilities from
    /// the full distribution. Ties favor smaller class IDs.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor, rows: &[tabrivet::Row<'_>]) -> anyhow::Result<()> {
    /// let inputs = model.transform_batch(rows)?;
    /// let guesses = model.top_classes_transformed(&inputs, 2)?;
    /// for list in guesses {
    ///     println!("winner: {} ({:.1}%)", list[0].class, list[0].probability * 100.);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn top_classes_transformed(
        &self,
        inputs: &DenseMatrix,
        k: usize,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.top_classes_transformed_at(inputs, k, 1.)
    }

    pub(super) fn top_classes_transformed_at(
        &self,
        inputs: &DenseMatrix,
        k: usize,
        scale: f64,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.profile.check_classes(k)?;
        let rows = self.check_transformed(inputs)?;
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return self.shared_fitted_lists(Inputs::Dense(inputs.as_flat()), k, scale);
        }
        let logits = self.net.score(inputs.as_flat(), rows)?;
        Ok(self.shortlists(&logits, k, scale))
    }

    /// Class shortlists for a fitted CSR batch on CPU. Keep probabilities
    /// from the full distribution. The input layout
    /// and limits are the same as [`Self::predict_sparse`].
    pub fn top_classes_sparse(&self, inputs: &CsrMatrix, k: usize) -> Result<Vec<Vec<ClassScore>>> {
        self.top_classes_sparse_at(inputs, k, 1.)
    }

    pub(super) fn top_classes_sparse_at(
        &self,
        inputs: &CsrMatrix,
        k: usize,
        scale: f64,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.profile.check_classes(k)?;
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            self.check_sparse(inputs)?;
            return self.shared_fitted_lists(Inputs::Sparse(inputs), k, scale);
        }
        let logits = self.run_sparse(inputs, false)?;
        Ok(self.shortlists(&logits, k, scale))
    }

    #[cfg(not(feature = "torch"))]
    fn shared_fitted_lists(
        &self,
        inputs: Inputs<'_>,
        k: usize,
        scale: f64,
    ) -> Result<Vec<Vec<ClassScore>>> {
        if self
            .net
            .pool_for(inputs.rows(self.profile.inputs()))
            .is_none()
        {
            return Scorer::new(&self.net, &self.profile).fitted(
                inputs,
                shared_top(self.profile.schema.classes.unwrap_or(2), k, scale),
            );
        }
        // Select on unscaled means even if calibration rounds two entries to zero.
        Ok(Self::mean_lists(self.shared_means(inputs, 1.)?, k, scale))
    }

    /// Rank classes from unmodified embeddings, with the same input contract
    /// as [`Self::predict_embeddings`]. Probabilities use all classes.
    pub fn top_classes_embeddings(
        &self,
        vectors: &Embeddings,
        k: usize,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.top_classes_embeddings_at(vectors, k, 1.)
    }

    pub(super) fn top_classes_embeddings_at(
        &self,
        vectors: &Embeddings,
        k: usize,
        scale: f64,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.profile.check_classes(k)?;
        let logits = self.score_embeddings(vectors)?;
        Ok(self.shortlists(&logits, k, scale))
    }

    fn shortlists(&self, logits: &[f32], k: usize, scale: f64) -> Vec<Vec<ClassScore>> {
        let mut list = Shortlist::default();
        logits
            .chunks_exact(self.profile.schema.outputs())
            .map(|row| list.select(row, k, scale).to_vec())
            .collect()
    }

    #[cfg(not(feature = "torch"))]
    fn mean_lists(means: Vec<metrics::Prediction>, k: usize, scale: f64) -> Vec<Vec<ClassScore>> {
        let mut list = Shortlist::default();
        means
            .into_iter()
            .map(|mut value| list.mean(&mut value, k, scale).to_vec())
            .collect()
    }

    /// Stream class ID and probability pairs to a new CSV. Rank numbers
    /// in the header start at 1. Input labels are optional.
    pub fn top_classes_csv(
        &self,
        input: &Path,
        output: &Path,
        batch_size: usize,
        k: usize,
    ) -> Result<u64> {
        self.top_classes_csv_at(input, output, batch_size, k, 1.)
    }

    pub(super) fn top_classes_csv_at(
        &self,
        input: &Path,
        output: &Path,
        batch_size: usize,
        k: usize,
        scale: f64,
    ) -> Result<u64> {
        let mut list = Shortlist::default();
        write_csv(
            &self.profile,
            input,
            output,
            batch_size,
            k,
            |batch, writer| {
                #[cfg(not(feature = "torch"))]
                if self.profile.model.shared_members > 1 {
                    for mut mean in self.shared_means(super::row::Inputs::Dense(&batch.x), 1.)? {
                        writer.serialize(list.mean(&mut mean, k, scale))?;
                    }
                    return Ok(());
                }
                let logits = self.net.logits(batch)?;
                for row in logits.chunks_exact(self.profile.schema.outputs()) {
                    writer.serialize(list.select(row, k, scale))?;
                }
                Ok(())
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_shortlist_matches_selection_and_report_ranks() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Shortlist.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 2500, "incomplete shortlist fixture");
        let mut list = Shortlist::default();
        for line in text.lines() {
            let row = line
                .split_ascii_whitespace()
                .map(str::parse::<i32>)
                .collect::<Result<Vec<_>, _>>()?;
            let [a, b, c, d, actual, rank] = row[..] else {
                anyhow::bail!("malformed Lean row")
            };
            let logits = [a, b, c, d].map(|v| v as f32);
            let actual = usize::try_from(actual)?;
            let rank = usize::try_from(rank)?;
            let (winner, _, _) = metrics::class_stats(&logits, 1., |_| {});
            assert_eq!(metrics::class_rank(&logits, winner, actual), rank, "{line}");
            for scale in [0.25, 1., 4.] {
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights = logits.map(|v| ((f64::from(v) - f64::from(max)) * scale).exp());
                let sum: f64 = weights.iter().sum();
                for k in 1..=logits.len() {
                    let guesses = list.select(&logits, k, scale);
                    let found = guesses.iter().position(|v| v.class == actual);
                    assert_eq!(
                        found,
                        (rank < k).then_some(rank),
                        "{line} k={k} scale={scale}"
                    );
                    for guess in guesses {
                        let expected = weights[guess.class] / sum;
                        assert!(
                            (guess.probability - expected).abs() < 1e-14,
                            "{line} k={k} scale={scale} class={}",
                            guess.class
                        );
                    }
                    if [a, b, c, d] == [-1001, -1000, -1, 0] && scale == 4. && k == 4 {
                        assert_eq!(
                            guesses.iter().map(|v| v.class).collect::<Vec<_>>(),
                            [3, 2, 1, 0]
                        );
                        assert_eq!(guesses[2].probability, 0.);
                        assert_eq!(guesses[3].probability, 0.);
                    }
                    if [a, b, c, d] == [0, 0, 0, 0] && k == 4 {
                        assert_eq!(
                            guesses.iter().map(|v| v.class).collect::<Vec<_>>(),
                            [0, 1, 2, 3]
                        );
                        assert!(guesses.iter().all(|v| v.probability == 0.25));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ties_signed_zero_and_underflow_keep_logit_order() {
        let mut list = Shortlist::default();
        let scores = list.select(&[-1001., -1000., 0., -0., 0.], 4, 1.);
        assert_eq!(
            scores.iter().map(|s| s.class).collect::<Vec<_>>(),
            [2, 3, 4, 1]
        );
        assert_eq!(scores[3].probability, 0.);
        assert_eq!(
            list.select(&[-0.], 1, 1.),
            [ClassScore {
                class: 0,
                probability: 0.5
            }]
        );
        let first = list.select(&[1., 1., 1.], 2, 1.);
        assert_eq!(
            first[1],
            ClassScore {
                class: 1,
                probability: 1. / 3.
            }
        );
    }
}
