//! Classifier consumers borrow one decoded probability row at a time. Nothing
//! passed to the consumer outlives the batch or a streamed singleton.
use super::{Ensemble, Predictor, data, finish_class, metrics};
use anyhow::{Result, ensure};
use std::path::Path;

#[derive(Default)]
pub(super) struct ClassBatch {
    sums: Vec<f64>,
    scratch: Vec<f64>,
}

pub(super) struct Row<'a> {
    pub best: usize,
    pub probabilities: &'a [f64],
    // A singleton preserves logit order even if two probabilities round
    // to the same value. Curves and loss still use decoded probabilities.
    pub(super) logits: Option<&'a [f32]>,
}

impl ClassBatch {
    pub(super) fn score(
        &mut self,
        mean: &Ensemble,
        batch: &data::Batch,
        emit: impl FnMut(usize, Row<'_>) -> Result<()>,
    ) -> Result<()> {
        self.score_with(mean, batch.y.len(), |model| model.net.logits(batch), emit)
    }

    // Keep one flat sum buffer independent of the number of members. A
    // singleton must emit while its original logits are still available.
    pub(super) fn score_with(
        &mut self,
        mean: &Ensemble,
        rows: usize,
        mut forward: impl FnMut(&Predictor) -> Result<Vec<f32>>,
        mut emit: impl FnMut(usize, Row<'_>) -> Result<()>,
    ) -> Result<()> {
        let width = mean.profile().schema.outputs();
        let classes = width.max(2);
        let members = mean.hashes.len();
        self.sums.clear();
        mean.visit(|member, model| {
            let logits = forward(model)?;
            ensure!(
                logits.len() == rows * width,
                "wrong classifier output width"
            );
            // The first forward validates the batch size, width and byte
            // limits. Reject malformed inputs before reserving a large sum.
            if member == 0 && members > 1 {
                self.sums.reserve(rows * classes);
            }
            for (i, z) in logits.chunks_exact(width).enumerate() {
                let best = metrics::softmax_into(z, 1., &mut self.scratch);
                if members == 1 {
                    emit(
                        i,
                        Row {
                            best,
                            probabilities: &self.scratch,
                            logits: Some(z),
                        },
                    )?;
                } else if member == 0 {
                    self.sums.extend_from_slice(&self.scratch);
                } else {
                    let start = i * classes;
                    let row = &mut self.sums[start..start + classes];
                    for (sum, p) in row.iter_mut().zip(&self.scratch) {
                        *sum += p;
                    }
                }
            }
            Ok(())
        })?;
        for (i, p) in self.sums.chunks_exact_mut(classes).enumerate() {
            let best = finish_class(p, members as f64)?;
            emit(
                i,
                Row {
                    best,
                    probabilities: p,
                    logits: None,
                },
            )?;
        }
        Ok(())
    }

    fn report(
        &mut self,
        mean: &Ensemble,
        batch: &data::Batch,
        groups: Option<&[u16]>,
        scores: &mut metrics::ClassificationScores,
    ) -> Result<()> {
        self.score(mean, batch, |i, row| {
            scores.add_decoded(
                groups.map_or(0, |ids| ids[i]),
                batch.y[i] as usize,
                row.probabilities,
                row.logits,
            )
        })
    }
}

impl Ensemble {
    fn classes(&self) -> Result<usize> {
        let schema = &self.profile().schema;
        ensure!(
            schema.task.is_classification(),
            "detailed evaluation requires a binary or multiclass classifier"
        );
        Ok(schema.classes.unwrap_or(2))
    }

    /// Score the same mean as [`Self::evaluate`] and return per-class errors,
    /// top-k accuracy, calibration and binary ROC AUC and average precision.
    /// Binary curves rank the exact `f64` probability of class 1. Only log
    /// loss floors the true probability at `1e-15`. For one member, class
    /// order still follows its logits, including ties after softmax rounding.
    /// Above 1,048,576 binary rows, the sort uses temporary files.
    pub fn classification_report(
        &self,
        path: &Path,
        batch_size: usize,
    ) -> Result<metrics::ClassificationReport> {
        self.classification_report_with_review(path, batch_size, &[])
    }

    /// As [`Self::classification_report`], with binary review queues at
    /// strictly increasing whole percentages (1–100). All budgets reuse
    /// the same pass and sort. An empty slice omits the queues.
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

    /// Score the mean probabilities with optional diagnostics.
    pub fn classification_report_with_options(
        &self,
        path: &Path,
        batch_size: usize,
        options: metrics::ClassificationOptions<'_>,
    ) -> Result<metrics::ClassificationReport> {
        let mut scores = metrics::ClassificationScores::configured(self.classes()?, options)?;
        let mut classes = ClassBatch::default();
        data::batches(path, self.profile(), true, batch_size, |batch| {
            classes.report(self, batch, None, &mut scores)
        })?;
        scores.finish()
    }

    /// Score a labeled CSV once, overall and by the original spelling of
    /// a feature or metadata column. The target cannot be the group key.
    /// Groups may interleave. Each binary budget rounds down separately.
    /// See [`crate::GroupedClassificationScores`] for limits. Binary scores
    /// share one 8 MiB sort buffer and spill above 524,288 rows.
    ///
    /// ```no_run
    /// use tabrivet::Ensemble;
    /// let mean = Ensemble::load(&["seed-42/best.safetensors", "seed-7/best.safetensors"])?;
    /// let report = mean.grouped_classification_report(
    ///     "examples/spam/validation.csv".as_ref(), "word_freq_make", 512, &[10],
    /// )?;
    /// let queue = &report.overall.review.unwrap().budgets[0];
    /// println!("Review {} messages; expect {} hits", queue.reviewed, queue.expected_positives);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn grouped_classification_report(
        &self,
        path: &Path,
        group_by: &str,
        batch_size: usize,
        percentages: &[u8],
    ) -> Result<metrics::GroupedClassificationReport> {
        let mut report =
            metrics::GroupedClassificationScores::new(self.classes()?)?.with_review(percentages)?;
        let mut classes = ClassBatch::default();
        data::grouped_batches(
            path,
            self.profile(),
            batch_size,
            group_by,
            &mut report.index,
            false,
            |batch, ids| classes.report(self, batch, Some(ids), &mut report.scores),
        )?;
        report.finish()
    }
}
