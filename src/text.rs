//! Short-text classification with a frozen binary vocabulary. Learn from
//! labeled CSVs with `text::Config` in training builds. The saved
//! SafeTensors file contains the ordered terms, labels and weights.
//! Prediction, embeddings and single-column deletions run on CPU with
//! `--no-default-features`.
//!
//! ```
//! # fn example() -> anyhow::Result<()> {
//! let model = tabrivet::text::Predictor::load("reviews.safetensors".as_ref())?;
//! let p = model.predict_one("A warm welcome")?;
//! for (label, probability) in model.labels().iter().zip(p) {
//!     println!("{label}: {probability:.3}");
//! }
//! # Ok(()) }
//! ```
mod rows;
#[cfg(feature = "train")]
mod train;
#[cfg(feature = "train")]
pub use train::{Config, Epoch, Report, Split};

use crate::{
    data::Dataset,
    features::{BinaryVocabulary, VocabularyLimits},
    matrix::classifier::{AblationBudget, Classifier, Output},
    storage,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

const MATRIX_BYTES: usize = 64 << 20;
const OUTPUT_BYTES: usize = 8 << 20;

/// One fitted model and its column mapping. Restore once for repeated calls.
#[derive(Debug)]
pub struct Predictor {
    model: Classifier,
    vocabulary: BinaryVocabulary,
    labels: Vec<String>,
    digest: String,
}

/// Select the contents of a new CSV.
#[derive(Clone, Copy, Debug)]
pub enum Export<'a> {
    /// Predicted label and probabilities in saved class order. First label wins ties.
    Probabilities,
    /// One post-ReLU vector per input, or class logits for logistic regression.
    Embeddings,
    /// Delete each active **column** separately. With character features,
    /// disabling a word column keeps all its triples. Limits apply per input row.
    Effects {
        label: &'a str,
        budget: AblationBudget,
    },
}

/// Counts and identities for an entire completed export.
#[derive(Debug, Serialize)]
pub struct ExportReport {
    pub input: Dataset,
    pub content_sha256: String,
    pub features: usize,
    pub active_entries: u64,
    /// Rows with no retained features, predicted from biases alone.
    pub empty_rows: u64,
    /// Excludes the CSV header.
    pub output_rows: u64,
}

impl Predictor {
    /// Verify and restore a sparse classifier (128 MiB file limit). Reject
    /// feature names that are not a canonical binary text vocabulary.
    pub fn load(path: &Path) -> Result<Self> {
        let saved = Classifier::load(path, 128 << 20)?;
        Ok(Self {
            model: saved.model,
            vocabulary: BinaryVocabulary::from_terms(saved.features, VocabularyLimits::default())?,
            labels: saved.labels,
            digest: saved.content_sha256,
        })
    }

    /// Ordered names corresponding to the probability columns.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Frozen encoder for composing with the low-level matrix API.
    pub fn vocabulary(&self) -> &BinaryVocabulary {
        &self.vocabulary
    }

    /// Sparse network for explicit byte budgets or custom output callbacks.
    pub fn classifier(&self) -> &Classifier {
        &self.model
    }

    /// Class probabilities for one document, in [`Self::labels`] order.
    pub fn predict_one(&self, text: &str) -> Result<Vec<f32>> {
        let x = self.vocabulary.transform([text], MATRIX_BYTES)?;
        Ok(self.model.predict_proba(&x, OUTPUT_BYTES)?.row(0)?.to_vec())
    }

    /// Stream an input CSV into a new file; commit only after clean EOF.
    /// Read only `text` for prediction. CSV column names are trimmed; field
    /// contents are preserved. Use 1–1024 documents per CSR batch (64 MiB
    /// logical limit) and up to 8 MiB of numeric prediction scratch.
    ///
    /// Effects use one-based data row numbers, in input order, then ascending
    /// feature ID. A bias-only row has a baseline and three empty fields
    /// (`feature`, `masked`, `difference`).
    pub fn export_csv(
        &self,
        input: &Path,
        text: &str,
        output: &Path,
        batch_size: usize,
        mode: Export<'_>,
    ) -> Result<ExportReport> {
        ensure!(
            (1..=1024).contains(&batch_size),
            "expected a text batch size in 1..=1024"
        );
        let mut docs = rows::open(input, text, None)?;
        storage::atomic(output, false, |file| {
            let mut writer = csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(file);
            let mut class = 0;
            match mode {
                Export::Probabilities => writer.write_record(
                    std::iter::once("prediction".to_owned())
                        .chain(self.labels.iter().map(|label| format!("p_{label}"))),
                )?,
                Export::Embeddings => writer.write_record(
                    (0..self.model.shape().embedding_width()).map(|i| format!("embedding_{i}")),
                )?,
                Export::Effects { label, .. } => {
                    class = self
                        .labels
                        .iter()
                        .position(|name| name == label)
                        .context("unknown class label")?;
                    writer.write_record([
                        "row",
                        "class",
                        "feature",
                        "baseline",
                        "masked",
                        "difference",
                    ])?;
                }
            }
            let (mut seen, mut active, mut empty) = (0u64, 0u64, 0u64);
            while let Some(first) = docs.next().transpose()? {
                let batch = std::iter::once(Ok(first))
                    .chain(docs.by_ref().take(batch_size - 1))
                    .map(|row| row.map(|r| r.0));
                let x = self
                    .vocabulary
                    .try_transform(batch, MATRIX_BYTES)
                    .with_context(|| format!("batch starting at data row {}", seen + 1))?;
                let summary = x.summary();
                active = active
                    .checked_add(summary.nonzero as u64)
                    .context("entry count overflow")?;
                empty += x.row_lengths().filter(|&n| n == 0).count() as u64;
                match mode {
                    Export::Probabilities => {
                        self.model
                            .stream(&x, Output::Probabilities, OUTPUT_BYTES, |_, p| {
                                let mut best = 0;
                                for j in 1..p.len() {
                                    if p[j] > p[best] {
                                        best = j;
                                    }
                                }
                                Ok(writer.serialize((&self.labels[best], p))?)
                            })?
                    }
                    Export::Embeddings => {
                        self.model
                            .stream(&x, Output::Embedding, OUTPUT_BYTES, |_, v| {
                                Ok(writer.serialize(v)?)
                            })?
                    }
                    Export::Effects { label, budget } => {
                        for i in 0..summary.rows {
                            let row = seen + i as u64 + 1;
                            let baseline = self
                                .model
                                .ablate_row(&x, i, class, budget, |e| {
                                    let term = self
                                        .vocabulary
                                        .terms()
                                        .nth(e.feature)
                                        .context("missing feature")?;
                                    Ok(writer.serialize((
                                        row,
                                        label,
                                        term,
                                        e.baseline,
                                        e.masked,
                                        e.difference,
                                    ))?)
                                })
                                .with_context(|| format!("explaining data row {row}"))?;
                            if x.row(i)?.is_empty() {
                                writer.serialize((row, label, "", baseline, "", ""))?;
                            }
                        }
                    }
                }
                seen += summary.rows as u64;
            }
            let input = docs.finish()?;
            ensure!(input.rows == seen);
            writer.flush()?;
            Ok(ExportReport {
                input,
                features: self.vocabulary.terms().len(),
                content_sha256: self.digest.clone(),
                active_entries: active,
                empty_rows: empty,
                output_rows: if matches!(mode, Export::Effects { .. }) {
                    active.checked_add(empty).context("output count overflow")?
                } else {
                    seen
                },
            })
        })
    }
}
