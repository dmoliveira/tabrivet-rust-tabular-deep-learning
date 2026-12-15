use super::{MATRIX_BYTES, OUTPUT_BYTES, Predictor};
use crate::{
    features::{BinaryRow, BinaryVocabulary},
    matrix::classifier::Scorer,
};
use anyhow::{Context, Result};

/// Reusable storage for scoring one message at a time.
///
/// A session borrows the frozen dictionary and network. Keep one session per
/// caller and share the [`Predictor`] across threads. Inputs and predictions
/// from previous calls do not contribute to the next prediction.
pub struct Session<'a> {
    vocabulary: &'a BinaryVocabulary,
    row: BinaryRow,
    scorer: Scorer<'a>,
}

impl Predictor {
    /// Prepare to score successive documents without building a matrix per call.
    /// The same model and document limits apply as for [`Self::predict_one`].
    ///
    /// ```no_run
    /// let model = tabrivet::text::Predictor::load("reviews.safetensors".as_ref())?;
    /// let mut session = model.session()?;
    /// for message in ["Delightful soup", "Disappointing soup"] {
    ///     let scores = session.predict_one(message)?;
    ///     for (label, p) in model.labels().iter().zip(scores) {
    ///         println!("{message}: {label} {p:.3}");
    ///     }
    /// }
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn session(&self) -> Result<Session<'_>> {
        let scorer = Scorer::for_text(
            &self.model,
            self.vocabulary.terms().len(),
            MATRIX_BYTES,
            OUTPUT_BYTES,
        )?;
        Ok(Session {
            vocabulary: &self.vocabulary,
            row: BinaryRow::default(),
            scorer,
        })
    }
}

impl Session<'_> {
    /// Borrow probabilities in [`Predictor::labels`] order until the next
    /// mutable use of this session. Use `.to_vec()` to keep a result.
    ///
    /// Text is limited to 4,096 UTF-8 bytes before lowercasing and 256 bytes
    /// per lowercase word, even for unknown words. An empty or all-unknown
    /// row still uses the model's biases. You can retry after an input error.
    pub fn predict_one(&mut self, text: &str) -> Result<&[f32]> {
        let columns = self
            .row
            .encode(self.vocabulary, text)
            .context("encoding document 1")?;
        self.scorer.presence(columns)
    }

    /// Heap capacity in bytes retained by this session's token, column,
    /// network and probability buffers. The first two grow with input length
    /// and term hits **before** deduplication. Drop the session to release them.
    ///
    /// Excludes the shared model, allocator overhead, stack, input text and
    /// temporary lowercase strings for inputs containing Greek capital sigma
    /// (`Σ`). This is not process peak RAM.
    pub fn buffer_bytes(&self) -> usize {
        self.row.buffer_bytes() + self.scorer.buffer_bytes()
    }
}

#[cfg(test)]
mod tests;
