//! Reuse the same hidden row for the output head and a labeled cosine lookup.
mod file;
mod report;
mod support;
#[cfg(test)]
mod tests;

use super::{
    Embeddings, Prediction, Predictor, Row, data, metrics, ranking, retrieval::Catalog, storage,
};
use crate::IndexPrecision;
use anyhow::{Result, ensure};
pub use report::{NeighborComparison, NeighborMetrics};
use std::path::Path;
pub use support::ReferenceSupport;

/// Settings for [`Predictor::neighbor_classifier`]. The default gives the
/// network and a vote from the closest three training rows equal weight.
#[derive(Debug, Clone, Copy)]
pub struct NeighborOptions {
    /// Number of neighbors, 1–65,536, capped at the reference row count.
    pub k: usize,
    /// Fraction of probability mass from votes. 0 = network, 1 = votes only.
    pub weight: f64,
    /// Rows per CSV batch (default 512).
    pub batch_size: usize,
    /// Logical index limit in bytes (default 256 MiB). See
    /// [`NeighborClassifier::index_bytes`].
    pub max_index_bytes: usize,
    /// Override the native predictor's CPU pool for search. By default
    /// Torch builds search serially on CPU. Accepts 1–256 threads.
    pub search_threads: Option<usize>,
}

impl Default for NeighborOptions {
    fn default() -> Self {
        Self {
            k: 3,
            weight: 0.5,
            batch_size: 512,
            max_index_bytes: 256 << 20,
            search_threads: None,
        }
    }
}

fn check_rule(k: usize, weight: f64) -> Result<()> {
    ranking::check_k(k)?;
    ensure!(
        (0.0..=1.0).contains(&weight),
        "neighbor weight must be in [0, 1]"
    );
    Ok(())
}

/// A binary or multiclass predictor with a reusable training index. Search
/// is exact unless you explicitly request [`IndexPrecision::Int8`].
///
/// By default, return `(1 − weight) × network probability + weight ×
/// fraction of neighbors with that label`. Every selected row has one
/// vote, including repeated rows and negative cosines. Earlier reference
/// rows win cosine ties. Smaller class IDs win tied probabilities. At
/// weight zero the original logit order is preserved and search is skipped.
/// Use [`Self::preserve_unrepresented`] for an incompletely labeled reference.
pub struct NeighborClassifier<'a> {
    model: &'a Predictor,
    index: ranking::CosineIndex,
    labels: Vec<u8>,
    support: ReferenceSupport,
    preserve: bool,
    source: Option<String>,
    options: NeighborOptions,
    search_below: Option<f64>,
}

impl Predictor {
    fn check_neighbors(&self, options: NeighborOptions) -> Result<()> {
        self.require_single()?;
        ensure!(
            self.profile.schema.task.is_classification(),
            "neighbor voting requires a binary or multiclass classifier"
        );
        check_rule(options.k, options.weight)?;
        self.profile.validate_batch(options.batch_size)
    }

    /// Encode a labeled reference CSV once and retain only its vectors,
    /// lengths and class IDs. Use training examples as the reference.
    /// Keep validation, calibration and evaluation rows out of the index.
    /// Cosine similarity requires nonzero embeddings.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// let classifier = model.neighbor_classifier(
    ///     "examples/letters/train.csv".as_ref(), Default::default(),
    /// )?;
    /// let report = classifier.compare_csv("examples/letters/validation.csv".as_ref())?;
    /// println!("fixed {} mistakes, introduced {}", report.helped, report.hurt);
    /// classifier.predict_csv("new.csv".as_ref(), "answers.csv".as_ref())?;
    /// # Ok(()) }
    /// ```
    pub fn neighbor_classifier(
        &self,
        reference: &Path,
        options: NeighborOptions,
    ) -> Result<NeighborClassifier<'_>> {
        self.neighbor_classifier_with_precision(reference, options, IndexPrecision::F32)
    }

    /// Like [`Self::neighbor_classifier`], with optional [int8 compression](ranking::CosineIndex::quantized).
    /// Only lookup uses rounded vectors. The network still scores the original
    /// embeddings, including for confidence routing. Compare both precisions
    /// on independent validation data: changing a neighbor can change a vote.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// let votes = model.neighbor_classifier_with_precision(
    ///     "examples/letters/train.csv".as_ref(),
    ///     Default::default(),
    ///     tabrivet::IndexPrecision::Int8,
    /// )?;
    /// let scores = votes.compare_csv("examples/letters/validation.csv".as_ref())?;
    /// println!("{} bytes, {} correct", votes.index_bytes(), scores.blended.correct);
    /// # Ok(()) }
    /// ```
    pub fn neighbor_classifier_with_precision(
        &self,
        reference: &Path,
        options: NeighborOptions,
        precision: IndexPrecision,
    ) -> Result<NeighborClassifier<'_>> {
        self.check_neighbors(options)?;
        let mut builder = Catalog::new(
            self,
            options.max_index_bytes,
            options.search_threads,
            precision,
        )?;
        let mut labels = Vec::new();
        let source = data::scan_batches(reference, &self.profile, options.batch_size, |batch| {
            builder.push(batch, batch.y.len())?;
            // The CSV decoder requires integer class IDs in 0..classes (at most 256).
            labels.try_reserve(batch.y.len())?;
            labels.extend(batch.y.iter().map(|&y| y as u8));
            Ok(())
        })?;
        Ok(NeighborClassifier {
            model: self,
            index: builder.finish(labels.len())?,
            support: ReferenceSupport::new(self.profile.schema.classes.unwrap_or(2), &labels)?,
            preserve: false,
            labels,
            source: Some(source.sha256),
            options,
            search_below: None,
        })
    }

    /// Take ownership of nonzero training embeddings and one class ID per
    /// row. These can come from dense or sparse inference. Use vectors from
    /// this exact model; width alone cannot establish the model's identity.
    pub fn neighbor_classifier_from_embeddings(
        &self,
        vectors: Embeddings,
        labels: Vec<u8>,
        options: NeighborOptions,
    ) -> Result<NeighborClassifier<'_>> {
        self.neighbor_classifier_from_embeddings_with_precision(
            vectors,
            labels,
            options,
            IndexPrecision::F32,
        )
    }

    /// Choose the index precision for [`Self::neighbor_classifier_from_embeddings`].
    /// The budget applies to the resulting index, excluding the input matrix.
    pub fn neighbor_classifier_from_embeddings_with_precision(
        &self,
        vectors: Embeddings,
        labels: Vec<u8>,
        options: NeighborOptions,
        precision: IndexPrecision,
    ) -> Result<NeighborClassifier<'_>> {
        self.check_neighbors(options)?;
        let (rows, width) = vectors.shape();
        ensure!(
            width == self.profile.model.width,
            "embedding width mismatch"
        );
        let classes = self.profile.schema.classes.unwrap_or(2);
        ensure!(
            rows == labels.len(),
            "expected one valid class ID per reference row"
        );
        let support = ReferenceSupport::new(classes, &labels)?;
        let bytes = precision.row_bytes(width)? + size_of::<u8>();
        ensure!(
            rows <= options.max_index_bytes / bytes,
            "reference index exceeds byte budget"
        );
        let pool = self.search_pool(options.search_threads)?;
        Ok(NeighborClassifier {
            model: self,
            index: ranking::CosineIndex::from_batch(vectors, pool, precision)?,
            support,
            preserve: false,
            labels,
            source: None,
            options,
            search_below: None,
        })
    }
}

// One reusable set of class-sized buffers per batch. Keep integer counts
// until the division so a tie doesn't depend on the order of the votes.
struct Scores {
    network: Vec<f64>,
    counts: Vec<u32>,
    blended: Vec<f64>,
    network_class: usize,
    prediction: usize,
    tail: f64,
    neighbors: usize,
}

fn blend(probability: f64, votes: u32, k: usize, weight: f64) -> f64 {
    (1. - weight) * probability + weight * (f64::from(votes) / k as f64)
}

impl Scores {
    fn new(classes: usize) -> Self {
        Self {
            network: Vec::with_capacity(classes),
            counts: vec![0; classes],
            blended: vec![0.; classes],
            network_class: 0,
            prediction: 0,
            tail: 0.,
            neighbors: 0,
        }
    }

    fn update(
        &mut self,
        logits: &[f32],
        labels: &[u8],
        hits: &[(usize, f64)],
        weight: f64,
        support: Option<&ReferenceSupport>,
    ) {
        self.network.clear();
        let sum;
        (self.network_class, _, sum, self.tail) =
            metrics::class_weights(logits, 1., |w| self.network.push(w));
        for p in &mut self.network {
            *p /= sum;
        }
        self.neighbors = hits.len();
        if hits.is_empty() {
            self.blended.copy_from_slice(&self.network);
            self.prediction = self.network_class;
            return;
        }
        self.counts.fill(0);
        for &(id, _) in hits {
            self.counts[usize::from(labels[id])] += 1;
        }
        if support.is_some_and(|s| s.represented() == 1) {
            // The sole represented class gets all of its original mass back.
            // Keep the logit winner even if probabilities round to a tie.
            self.blended.copy_from_slice(&self.network);
            self.prediction = self.network_class;
            return;
        }
        self.prediction = support::mix(
            &self.network,
            &self.counts,
            hits.len(),
            weight,
            support,
            &mut self.blended,
        );
    }
}

impl NeighborClassifier<'_> {
    /// Number of indexed labeled examples.
    pub fn reference_rows(&self) -> usize {
        self.labels.len()
    }

    /// Borrow the existing search index to inspect matches without rebuilding
    /// it. Use original embeddings from the same predictor. Direct searches
    /// use the requested `k` independently of the vote rule or cutoff.
    pub fn index(&self) -> &ranking::CosineIndex {
        &self.index
    }

    /// Training class IDs in catalog order. Index by the zero-based row ID
    /// returned by [`Self::index`]'s search methods.
    pub fn reference_labels(&self) -> &[u8] {
        &self.labels
    }

    /// Class presence across the entire reference, independent of k and
    /// any confidence routing. Derived from the labels once at construction.
    pub fn reference_support(&self) -> &ReferenceSupport {
        &self.support
    }

    /// Keep network probabilities of classes missing from the reference.
    /// Redistribute only the represented mass. A represented class with no
    /// hits still participates. Complete references use the original rule.
    pub fn preserve_unrepresented(mut self) -> Self {
        self.preserve = true;
        self
    }

    fn partial_support(&self) -> Option<&ReferenceSupport> {
        (self.preserve && !self.support.complete()).then_some(&self.support)
    }

    /// SHA-256 of the bytes read from the reference CSV, or `None` for
    /// an index built directly from embeddings.
    pub fn reference_sha256(&self) -> Option<&str> {
        self.source.as_deref()
    }

    /// Coordinate encoding used for search. The network head always uses
    /// the uncompressed embedding.
    pub fn index_precision(&self) -> IndexPrecision {
        self.index.precision()
    }

    /// Logical bytes: `4 × width + 9` per float32 reference row, or
    /// `width + 9` with [`IndexPrecision::Int8`], including its
    /// float64 norm and one-byte label. Excludes spare capacity, the
    /// predictor, class flags, workers, search scratch and query buffers.
    pub fn index_bytes(&self) -> usize {
        self.index.storage_bytes() + self.labels.len()
    }

    /// Try a new vote count and weight without rebuilding the index.
    pub fn with_rule(mut self, k: usize, weight: f64) -> Result<Self> {
        check_rule(k, weight)?;
        self.options.k = k;
        self.options.weight = weight;
        Ok(self)
    }

    /// Search only when the network's highest probability is **strictly
    /// below** `confidence` (0–1). Other rows keep the network's class and
    /// probabilities unchanged. This can change accuracy and calibration:
    /// measure both rules on a validation split. The index still occupies
    /// the same space. [`Self::with_rule`] preserves the confidence cutoff.
    pub fn with_search_below(mut self, confidence: f64) -> Result<Self> {
        ensure!(
            (0.0..=1.0).contains(&confidence),
            "search confidence must be in [0, 1]"
        );
        self.search_below = Some(confidence);
        Ok(self)
    }

    /// Classify rows in schema order, computing each embedding only once.
    pub fn predict_batch(&self, rows: &[Row<'_>]) -> Result<Vec<Prediction>> {
        self.predict_embeddings(&self.model.embed_batch(rows)?)
    }

    /// Classify the original, unnormalized hidden vectors. The output
    /// layer needs their magnitudes even though cosine similarity does not.
    pub fn predict_embeddings(&self, vectors: &Embeddings) -> Result<Vec<Prediction>> {
        let mut out = Vec::new();
        self.visit(vectors, |_, _, scores| {
            out.push(Prediction::Classification {
                prediction: scores.prediction,
                probabilities: scores.blended.clone(),
            });
            Ok(())
        })?;
        Ok(out)
    }

    fn visit(
        &self,
        vectors: &Embeddings,
        mut emit: impl FnMut(usize, &[f32], &Scores) -> Result<()>,
    ) -> Result<()> {
        let raw = self.model.score_embeddings(vectors)?;
        let width = self.model.profile.schema.outputs();
        let mut scores = Scores::new(width.max(2));
        let support = self.partial_support();
        let mut score = |i: usize, hits: &[(usize, f64)]| {
            let logits = &raw[i * width..(i + 1) * width];
            scores.update(logits, &self.labels, hits, self.options.weight, support);
            emit(i, logits, &scores)
        };
        if self.options.weight == 0. {
            return (0..vectors.shape().0).try_for_each(|i| score(i, &[]));
        }
        let Some(cutoff) = self.search_below else {
            return self.index.search_each(vectors, self.options.k, score);
        };
        // Keep just the IDs, not a copy of the selected rows or a full
        // probability matrix. The maximum shifted softmax weight is one.
        let selected: Vec<_> = raw
            .chunks_exact(width)
            .enumerate()
            .filter_map(|(i, logits)| {
                let (_, _, sum) = metrics::class_stats(logits, 1., |_| {});
                (1. / sum < cutoff).then_some(i)
            })
            .collect();
        let mut next = 0;
        self.index
            .search_selected_each(vectors, &selected, self.options.k, |i, hits| {
                for skipped in next..i {
                    score(skipped, &[])?;
                }
                next = i + 1;
                score(i, hits)
            })?;
        (next..vectors.shape().0).try_for_each(|i| score(i, &[]))
    }

    fn embed(&self, batch: &data::Batch) -> Result<Embeddings> {
        let vectors = self.model.net.embed(&batch.x, batch.y.len())?;
        Embeddings::from_flat(self.model.profile.model.width, vectors)
    }

    /// Stream predictions to a new CSV with the same columns as
    /// [`Predictor::predict_csv`]. Input labels are optional and ignored.
    pub fn predict_csv(&self, input: &Path, output: &Path) -> Result<u64> {
        storage::atomic(output, false, |file| {
            let mut writer = super::numeric::NumericWriter::new(file, &self.model.profile.schema)?;
            let rows = data::batches(
                input,
                &self.model.profile,
                false,
                self.options.batch_size,
                |batch| {
                    self.visit(&self.embed(batch)?, |_, _, scores| {
                        writer.class(scores.prediction, &scores.blended)
                    })
                },
            )?;
            writer.finish()?;
            Ok(rows)
        })
    }
}
