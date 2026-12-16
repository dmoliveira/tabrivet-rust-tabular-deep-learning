//! Short-text search and classification. For unlabeled documents, create
//! a [`SearchIndex`] and find similar text with BM25 or TF-IDF. You can
//! [save the index](SearchIndex::save) for use in another process. For
//! classification with a frozen binary vocabulary, learn from
//! labeled CSVs with `text::Config` in training builds. The saved
//! SafeTensors file contains the ordered terms, labels and weights.
//! [Inspection](inspect), prediction, evaluation, embeddings and single-column
//! deletions run on CPU with `--no-default-features`.
//! For a stream of individual messages, create one [`Session`] per caller.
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
mod search;
mod session;
pub use crate::matrix::classifier::PredictionWithEmbedding;
pub use search::{
    SearchExport, SearchIndex, SearchIndexInfo, SearchMethod, SearchOptions, SearchReport,
    SearchSession, SearchSource,
};
pub use session::Session;
#[cfg(feature = "train")]
mod train;
#[cfg(feature = "train")]
pub use train::{Config, Epoch, Report, Split};

use crate::{
    ClassificationReport, ClassificationScores, GroupedClassificationReport,
    GroupedClassificationScores,
    data::Dataset,
    features::{BinaryVocabulary, TextFeatures, VocabularyLimits},
    matrix::{
        CsrMatrix,
        classifier::{AblationBudget, Architecture, Classifier, Output},
    },
    storage,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

const MATRIX_BYTES: usize = 64 << 20;
const OUTPUT_BYTES: usize = 8 << 20;
const MODEL_BYTES: usize = 128 << 20;

/// Verified model identity and serving dimensions. The vocabulary and
/// weights are checked but not included in this report.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Inspection {
    /// Sparse model format, currently 1.
    pub version: u32,
    /// Ordered feature names, labels, architecture and parameters enter the digest.
    pub content_sha256: String,
    /// Total file length, including the SafeTensors envelope.
    pub artifact_bytes: usize,
    /// Class names in probability order.
    pub labels: Vec<String>,
    /// Effective extractor on load. Only retained triples enable triple lookup.
    pub features: TextFeatures,
    /// Total input columns: `words + trigrams`.
    pub terms: usize,
    pub words: usize,
    pub trigrams: usize,
    /// UTF-8 bytes in retained term names, including triple markers.
    pub term_bytes: usize,
    pub architecture: Architecture,
    /// Logit count for logistic models, hidden width for ReLU.
    pub embedding_width: usize,
    /// Number of float32 weights and biases.
    pub parameters: usize,
    /// Exact tensor payload size in bytes.
    pub parameter_bytes: usize,
}

fn term_counts<'a>(terms: impl Iterator<Item = &'a str>) -> (usize, usize) {
    terms.fold((0, 0), |(bytes, triples), term| {
        (
            bytes + term.len(),
            triples + usize::from(term.starts_with('~')),
        )
    })
}

/// Verify a saved text model without building a predictor. Checks the
/// complete file, including the canonical vocabulary and every float32
/// parameter, with at most 64 KiB of weight scratch. Decoding the header
/// and names requires additional memory. No CSV or training build required.
///
/// ```no_run
/// let info = tabrivet::text::inspect("reviews.safetensors".as_ref())?;
/// println!("{} terms, {} bytes of weights", info.terms, info.parameter_bytes);
/// for (column, label) in info.labels.iter().enumerate() {
///     println!("{column}: {label}");
/// }
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn inspect(path: &Path) -> Result<Inspection> {
    let saved = Classifier::inspect(path, MODEL_BYTES)?;
    let features = BinaryVocabulary::validate_terms(&saved.features, VocabularyLimits::default())?;
    let (term_bytes, trigrams) = term_counts(saved.features.iter().map(String::as_str));
    let parameters = saved.shape.parameter_count()?;
    Ok(Inspection {
        version: saved.version,
        content_sha256: saved.content_sha256,
        artifact_bytes: saved.artifact_bytes,
        labels: saved.labels,
        features,
        terms: saved.shape.features,
        words: saved.shape.features - trigrams,
        trigrams,
        term_bytes,
        architecture: saved.shape.architecture,
        embedding_width: saved.shape.embedding_width(),
        parameters,
        parameter_bytes: parameters * size_of::<f32>(),
    })
}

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
    /// Prediction and probability columns followed by the embedding columns.
    /// Encode and project each row once, as in [`Session::predict_with_embedding`].
    ProbabilitiesAndEmbeddings,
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
    /// Auxiliary vocabulary lookup bytes, excluding the term names.
    pub lookup_bytes: usize,
    pub active_entries: u64,
    /// Rows with no retained features, predicted from biases alone.
    pub empty_rows: u64,
    /// Excludes the CSV header.
    pub output_rows: u64,
}

/// Metrics for the exact probabilities written by [`Export::Probabilities`].
#[derive(Debug, Serialize)]
pub struct Evaluation<S = ClassificationReport> {
    pub input: Dataset,
    pub content_sha256: String,
    /// Class IDs in the report correspond to indices in this list.
    pub labels: Vec<String>,
    /// Auxiliary vocabulary lookup bytes, excluding the term names.
    pub lookup_bytes: usize,
    pub active_entries: u64,
    /// Bias-only predictions also count towards all metrics.
    pub empty_rows: u64,
    pub scores: S,
}

impl Predictor {
    /// Verify and restore a sparse classifier (128 MiB file limit). Reject
    /// feature names that are not a canonical binary text vocabulary.
    pub fn load(path: &Path) -> Result<Self> {
        let saved = Classifier::load(path, MODEL_BYTES)?;
        Ok(Self {
            model: saved.model,
            vocabulary: BinaryVocabulary::from_terms(saved.features, VocabularyLimits::default())?,
            labels: saved.labels,
            digest: saved.content_sha256,
        })
    }

    /// Verified identity of this model, including its vocabulary and label order.
    pub fn content_sha256(&self) -> &str {
        &self.digest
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

    /// Owned class probabilities for one document, in [`Self::labels`] order.
    /// To reuse buffers between calls, use [`Self::session`] instead.
    pub fn predict_one(&self, text: &str) -> Result<Vec<f32>> {
        let x = self.vocabulary.transform([text], MATRIX_BYTES)?;
        Ok(self.model.predict_proba(&x, OUTPUT_BYTES)?.into_flat())
    }

    // Stream text directly into the CSR builder. Only requested class and
    // group IDs need to survive until the batch has been encoded.
    fn batches(
        &self,
        mut docs: rows::Documents<'_>,
        batch_size: usize,
        mut emit: impl FnMut(u64, &CsrMatrix, &[usize], Option<&[u16]>) -> Result<()>,
    ) -> Result<(Dataset, u64, u64)> {
        ensure!(
            (1..=1024).contains(&batch_size),
            "expected a text batch size in 1..=1024"
        );
        let (mut seen, mut active, mut empty) = (0u64, 0u64, 0u64);
        let mut labels = Vec::new();
        while let Some(first) = docs.next().transpose()? {
            labels.clear();
            let batch = std::iter::once(Ok(first))
                .chain(docs.by_ref().take(batch_size - 1))
                .map(|row| {
                    let (text, label) = row?;
                    if let Some(label) = label {
                        labels.push(label);
                    }
                    Ok(text)
                });
            let x = self
                .vocabulary
                .try_transform(batch, MATRIX_BYTES)
                .with_context(|| format!("batch starting at data row {}", seen + 1))?;
            let summary = x.summary();
            active = active
                .checked_add(summary.nonzero as u64)
                .context("entry count overflow")?;
            empty += x.row_lengths().filter(|&n| n == 0).count() as u64;
            emit(
                seen,
                &x,
                &labels,
                docs.groups.as_ref().map(|g| g.ids.as_slice()),
            )?;
            if let Some(groups) = &mut docs.groups {
                groups.ids.clear();
            }
            seen += summary.rows as u64;
        }
        let input = docs.finish()?;
        ensure!(input.rows == seen);
        Ok((input, active, empty))
    }

    /// Evaluate a labeled CSV in batches of 1–1024 documents. Scores use
    /// [`ClassificationScores::push_probabilities`] on the same `f32` values
    /// as prediction. The training history instead measures loss from logits.
    ///
    /// For a binary model, optionally measure how many class-1 rows land in
    /// the top percentages of the list (e.g. `&[5, 10]`). Pass `&[]` to skip.
    /// Exact binary ROC/AP can spill sorted runs to the temporary directory.
    ///
    /// ```no_run
    /// use tabrivet::text::Predictor;
    /// let model = Predictor::load("reviews.safetensors".as_ref())?;
    /// let result = model.evaluate_csv(
    ///     "examples/reviews/validation.csv".as_ref(), "text", "label", 128, &[25, 50],
    /// )?;
    /// println!("Log loss ↓ {:.4}", result.scores.metrics.score());
    /// if let Some(review) = result.scores.review {
    ///     println!("{}", review.table()?);
    /// }
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn evaluate_csv(
        &self,
        input: &Path,
        text: &str,
        target: &str,
        batch_size: usize,
        review_percent: &[u8],
    ) -> Result<Evaluation> {
        let mut scores =
            ClassificationScores::new(self.labels.len())?.with_review(review_percent)?;
        let docs = rows::open(input, text, Some((target, &self.labels)))?;
        let (input, active_entries, empty_rows) =
            self.score_documents(docs, batch_size, &mut scores)?;
        Ok(self.evaluation(input, active_entries, empty_rows, scores.finish()?))
    }

    /// Evaluate exact exported probabilities both overall and by an extra
    /// CSV column. Group IDs need not be sorted and never enter the vocabulary.
    /// Each binary review percentage is applied separately to every group.
    /// See [`GroupedClassificationScores`] for ID and memory limits.
    pub fn evaluate_grouped_csv(
        &self,
        input: &Path,
        text: &str,
        target: &str,
        group_by: &str,
        batch_size: usize,
        review_percent: &[u8],
    ) -> Result<Evaluation<GroupedClassificationReport>> {
        let mut grouped =
            GroupedClassificationScores::new(self.labels.len())?.with_review(review_percent)?;
        let docs = rows::open_with_groups(
            input,
            text,
            Some((target, &self.labels)),
            Some((group_by, &mut grouped.index)),
        )?;
        let (input, active_entries, empty_rows) =
            self.score_documents(docs, batch_size, &mut grouped.scores)?;
        Ok(self.evaluation(input, active_entries, empty_rows, grouped.finish()?))
    }

    fn score_documents(
        &self,
        docs: rows::Documents<'_>,
        batch_size: usize,
        scores: &mut ClassificationScores,
    ) -> Result<(Dataset, u64, u64)> {
        self.batches(docs, batch_size, |_, x, labels, groups| {
            self.model
                .stream(x, Output::Probabilities, OUTPUT_BYTES, |i, p| {
                    scores.probabilities_at(groups.map_or(0, |ids| ids[i]), labels[i], p)
                })
        })
    }

    fn evaluation<S>(
        &self,
        input: Dataset,
        active_entries: u64,
        empty_rows: u64,
        scores: S,
    ) -> Evaluation<S> {
        Evaluation {
            input,
            content_sha256: self.digest.clone(),
            labels: self.labels.clone(),
            lookup_bytes: self.vocabulary.lookup_bytes(),
            active_entries,
            empty_rows,
            scores,
        }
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
        let docs = rows::open(input, text, None)?;
        storage::atomic(output, false, |file| {
            let mut writer = csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(file);
            let mut class = 0;
            let probabilities = std::iter::once("prediction".to_owned())
                .chain(self.labels.iter().map(|label| format!("p_{label}")));
            let embeddings =
                (0..self.model.shape().embedding_width()).map(|i| format!("embedding_{i}"));
            match mode {
                Export::Probabilities => writer.write_record(probabilities)?,
                Export::Embeddings => writer.write_record(embeddings)?,
                Export::ProbabilitiesAndEmbeddings => {
                    writer.write_record(probabilities.chain(embeddings))?
                }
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
            let (input, active, empty) = self.batches(docs, batch_size, |seen, x, _, _| {
                match mode {
                    Export::Probabilities => {
                        self.model
                            .stream(x, Output::Probabilities, OUTPUT_BYTES, |_, p| {
                                let best = crate::metrics::best_class(p);
                                Ok(writer.serialize((&self.labels[best], p))?)
                            })?
                    }
                    Export::Embeddings => {
                        self.model
                            .stream(x, Output::Embedding, OUTPUT_BYTES, |_, v| {
                                Ok(writer.serialize(v)?)
                            })?
                    }
                    Export::ProbabilitiesAndEmbeddings => {
                        self.model
                            .stream_with_embeddings(x, OUTPUT_BYTES, |_, row| {
                                let best = crate::metrics::best_class(row.probabilities);
                                Ok(writer.serialize((
                                    &self.labels[best],
                                    row.probabilities,
                                    row.embedding,
                                ))?)
                            })?
                    }
                    Export::Effects { label, budget } => {
                        for i in 0..x.shape().0 {
                            let row = seen + i as u64 + 1;
                            let baseline = self
                                .model
                                .ablate_row(x, i, class, budget, |e| {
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
                Ok(())
            })?;
            let seen = input.rows;
            writer.flush()?;
            Ok(ExportReport {
                input,
                features: self.vocabulary.terms().len(),
                lookup_bytes: self.vocabulary.lookup_bytes(),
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
