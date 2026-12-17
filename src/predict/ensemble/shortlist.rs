//! Select only after all the members have contributed every probability.
use super::{
    ClassBatch, CsrMatrix, DenseMatrix, Ensemble, Predictor, Row, classification, metrics,
};
use crate::{
    ClassScore,
    config::MAX_CLASSES,
    predict::shortlist::{entries, prefix, write_csv},
};
use anyhow::Result;
use std::path::Path;

impl classification::Row<'_> {
    fn top<'a>(
        &'a self,
        indices: &'a mut [usize; MAX_CLASSES],
        k: usize,
    ) -> impl ExactSizeIterator<Item = ClassScore> + 'a {
        let order = match self.logits {
            Some(z) => prefix(
                indices,
                metrics::class_logits(z, &mut [0.; 2]),
                self.best,
                k,
            ),
            None => prefix(indices, self.probabilities, self.best, k),
        };
        entries(order, self.probabilities)
    }
}

impl Ensemble {
    /// Return the `k` most likely classes for a raw row. Each model contributes
    /// **all** its probabilities before selection. Ties in the `f64` means
    /// favor smaller class IDs. With one model, rank its original logits,
    /// even if rounding makes two probabilities equal.
    ///
    /// `k` must be between one and the class count, inclusive. Probabilities
    /// refer to the full distribution, so a partial list can sum to less than one.
    ///
    /// ```no_run
    /// # fn example(models: &tabrivet::Ensemble, row: tabrivet::Row<'_>) -> anyhow::Result<()> {
    /// let top = models.top_classes(row, 2)?;
    /// println!("First choice: {} ({:.1}%)", top[0].class, 100. * top[0].probability);
    /// # Ok(()) }
    /// ```
    pub fn top_classes(&self, row: Row<'_>, k: usize) -> Result<Vec<ClassScore>> {
        let mut answers = self.top_classes_batch(&[row], k)?;
        Ok(answers.pop().expect("one row"))
    }

    /// One [class shortlist](Self::top_classes) per raw row, in input order.
    /// Encode numeric and categorical inputs once per batch. With
    /// [`Self::stream`], reopen and verify each model once per batch.
    pub fn top_classes_batch(&self, rows: &[Row<'_>], k: usize) -> Result<Vec<Vec<ClassScore>>> {
        let mut encoded = Vec::new();
        self.class_lists(rows.len(), k, |model| {
            if encoded.is_empty() {
                encoded = model.encode_batch(rows.iter().copied())?;
            }
            // Match predict_mixed_batch's packed single-row path, including
            // LibTorch's size-limited CPU cache. Rounding can decide a tie.
            if rows.len() == 1
                && let Some(single) = model.compact()
            {
                let mut z = vec![0.; model.profile().schema.outputs()];
                model.compact_logits(single, &encoded, &mut z)?;
                return Ok(z);
            }
            model.net.score(&encoded, rows.len())
        })
    }

    /// Return `k` classes per fitted dense row. Use the same feature order,
    /// scales, knots and category IDs as [`Self::predict_transformed`].
    pub fn top_classes_transformed(
        &self,
        inputs: &DenseMatrix,
        k: usize,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.class_lists(inputs.shape().0, k, |model| {
            let rows = model.check_transformed(inputs)?;
            model.net.score(inputs.as_flat(), rows)
        })
    }

    /// Return `k` classes per fitted CSR row without densifying. The input
    /// layout and byte limits are the same as for [`Self::predict_sparse`].
    pub fn top_classes_sparse(&self, inputs: &CsrMatrix, k: usize) -> Result<Vec<Vec<ClassScore>>> {
        self.class_lists(inputs.shape().0, k, |model| model.run_sparse(inputs, false))
    }

    fn class_lists(
        &self,
        rows: usize,
        k: usize,
        forward: impl FnMut(&Predictor) -> Result<Vec<f32>>,
    ) -> Result<Vec<Vec<ClassScore>>> {
        self.profile().check_classes(k)?;
        let mut answers = Vec::new();
        let mut indices = [0; MAX_CLASSES];
        ClassBatch::default().score_with(self, rows, forward, |i, row| {
            if i == 0 {
                answers.reserve_exact(rows);
            }
            answers.push(row.top(&mut indices, k).collect());
            Ok(())
        })?;
        Ok(answers)
    }

    /// Write `k` class ID and probability pairs per input row, in rank order.
    /// Labels are optional. Uses the same CSV layout as [`Predictor::top_classes_csv`].
    /// Publish a new file only after all batches and members succeed.
    /// To rank items within a group, use [`Self::recommend_csv`] instead.
    pub fn top_classes_csv(
        &self,
        input: &Path,
        output: &Path,
        batch_size: usize,
        k: usize,
    ) -> Result<u64> {
        let mut classes = ClassBatch::default();
        let mut indices = [0; MAX_CLASSES];
        let mut list = Vec::new();
        write_csv(
            self.profile(),
            input,
            output,
            batch_size,
            k,
            |batch, writer| {
                classes.score(self, batch, |_, row| {
                    list.clear();
                    list.extend(row.top(&mut indices, k));
                    writer.serialize(&list)?;
                    Ok(())
                })
            },
        )
    }
}
