//! Reuse one loaded network for in-process or CSV inference.
mod benchmark;
mod blend;
mod calibration;
mod ensemble;
mod history;
mod numeric;
mod rank;
mod retrieval;
#[cfg(not(feature = "torch"))]
pub(crate) mod shared;
mod shortlist;
mod temperature;
mod threshold;
mod transform;
mod units;
pub use benchmark::Benchmark;
pub use blend::{
    NeighborClassifier, NeighborComparison, NeighborMetrics, NeighborOptions, ReferenceSupport,
};
pub use calibration::{Calibrated, Calibration, Coverage, Region};
pub use ensemble::Ensemble;
#[cfg(feature = "train")]
pub(crate) use numeric::FoldWriter;
pub use rank::{EnsembleRankSession, RankSession, RankedRow};
pub use retrieval::{RetrievalOptions, RetrievalReport};
pub use shortlist::{ClassScore, ClassSession};
pub use temperature::{Temperature, TemperatureFit, TemperatureScaled};
pub use threshold::{
    BinaryDecision, BinaryThreshold, DecisionMetrics, DecisionReport, ErrorCosts, Thresholded,
};

#[cfg(all(test, feature = "torch"))]
mod tests;

use crate::{
    Embeddings, artifact,
    config::Task,
    data::{self, Profile},
    device::Backend,
    metrics::{self, Metrics, Prediction},
    model::{Network, row},
    ranking::{self, Neighbor, TopK},
    storage,
};
use anyhow::{Context, Result, ensure};
use std::path::Path;
#[cfg(feature = "torch")]
use std::sync::{Arc, Mutex, Weak};

/// A borrowed row for batch inference. Each slice follows its own schema order.
/// Leave a slice empty when the corresponding feature list is empty.
#[derive(Debug, Clone, Copy, Default)]
pub struct Row<'a> {
    pub numeric: &'a [Option<f32>],
    pub categorical: &'a [Option<&'a str>],
}

impl<'a> Row<'a> {
    pub fn new(numeric: &'a [Option<f32>], categorical: &'a [Option<&'a str>]) -> Self {
        Self {
            numeric,
            categorical,
        }
    }

    fn validate(self, profile: &Profile, number: usize) -> Result<()> {
        ensure!(
            self.numeric.len() == profile.columns.len(),
            "row {number} width differs from model"
        );
        ensure!(
            self.categorical.len() == profile.vocabularies.len(),
            "row {number} category count differs from model; use predict_mixed for text columns"
        );
        // Reject invalid numbers before a clipped ramp could turn ±∞ into an endpoint.
        ensure!(
            self.numeric.iter().flatten().all(|x| x.is_finite()),
            "non-finite input in row {number}, use None for missing values"
        );
        if !profile.schema.hash_buckets.is_empty() {
            for (vocab, value) in profile.vocabularies.iter().zip(self.categorical) {
                if vocab.hash_buckets().is_some()
                    && let Some(value) = value
                {
                    data::validate_category(value.trim())
                        .with_context(|| format!("row {number}: invalid hashed input"))?;
                }
            }
        }
        Ok(())
    }
}

/// A reusable model with fitted normalization and no training state.
///
/// ```no_run
/// use std::path::Path;
/// use tabrivet::{Predictor, device::Backend};
///
/// # fn main() -> anyhow::Result<()> {
/// let model = Predictor::load(Path::new("runs/flowers/best.safetensors"), Backend::Cpu)?;
/// let rows = [[Some(5.1), Some(3.5), Some(1.4), Some(0.2)],
///             [Some(6.6), None, Some(4.6), Some(1.3)]];
/// let predictions = model.predict_batch(&rows)?;
/// assert_eq!(predictions.len(), rows.len());
/// # Ok(()) }
/// ```
pub struct Predictor {
    profile: Profile,
    content_sha256: String,
    checkpoint_inputs: Option<data::Inputs>,
    net: Network,
    #[cfg(feature = "torch")]
    single: Option<row::RowNetwork>,
    // Large CPU weights are shared only while a packed caller is alive.
    // Never use this cache to change the ordinary LibTorch prediction path.
    #[cfg(feature = "torch")]
    packed: Mutex<Weak<row::RowNetwork>>,
}

// GEMM can round identical rows differently depending on their position
// in a tile. A single bit can change a class or set membership at a cutoff.
// Use the same row kernel to choose and apply all cutoffs on CPU.
enum Kernel<'a> {
    Native(&'a row::RowNetwork),
    #[cfg(feature = "torch")]
    Packed(Arc<row::RowNetwork>),
    #[cfg(feature = "torch")]
    Accelerator(&'a Network),
}

impl<'a> Kernel<'a> {
    fn new(model: &'a Predictor) -> Result<Self> {
        model.require_single()?;
        #[cfg(not(feature = "torch"))]
        return Ok(Self::Native(&model.net));
        #[cfg(feature = "torch")]
        if let Some(net) = &model.single {
            Ok(Self::Native(net))
        } else if model.net.weights[0].device() == tch::Device::Cpu {
            let mut cache = model.packed.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(net) = cache.upgrade() {
                return Ok(Self::Packed(net));
            }
            let net = Arc::new(row::RowNetwork::from_cpu(&model.net.weights)?);
            *cache = Arc::downgrade(&net);
            Ok(Self::Packed(net))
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

    fn cpu(&self) -> Option<&row::RowNetwork> {
        match self {
            Self::Native(net) => Some(net),
            #[cfg(feature = "torch")]
            Self::Packed(net) => Some(net),
            #[cfg(feature = "torch")]
            Self::Accelerator(_) => None,
        }
    }
}

impl Predictor {
    #[cfg(feature = "torch")]
    pub fn load(path: &Path, device: Backend) -> Result<Self> {
        let device = device.device()?;
        artifact::with_verified(path, |state| {
            let net = Network::load(state.weights()?, device, false)?;
            let single = if device == tch::Device::Cpu {
                row::RowNetwork::cache(&state)
            } else {
                None
            };
            Ok(Self {
                profile: state.header.profile,
                content_sha256: state.content_sha256,
                checkpoint_inputs: state.header.progress.map(|p| p.inputs),
                net,
                single,
                packed: Mutex::default(),
            })
        })
    }

    #[cfg(not(feature = "torch"))]
    pub fn load(path: &Path, device: Backend) -> Result<Self> {
        device.resolve()?;
        artifact::with_verified(path, |state| {
            let net = Network::pack(&state);
            Ok(Self {
                profile: state.header.profile,
                content_sha256: state.content_sha256,
                checkpoint_inputs: state.header.progress.map(|p| p.inputs),
                net,
            })
        })
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    fn require_single(&self) -> Result<()> {
        ensure!(
            self.profile.model.shared_members == 1,
            "this operation requires model.shared_members = 1; use predict or evaluate for a shared ensemble"
        );
        Ok(())
    }

    /// Verified identity of the loaded artifact, including its preprocessing.
    pub fn content_sha256(&self) -> &str {
        &self.content_sha256
    }

    /// Set an isolated native CPU thread budget. Single-row calls stay serial.
    #[cfg(not(feature = "torch"))]
    pub fn with_threads(mut self, threads: usize) -> Result<Self> {
        self.net.pool = crate::model::pool(threads)?;
        Ok(self)
    }

    /// Reuse another native predictor's CPU pool instead of starting a second
    /// set of workers. The pool lives until its last user is dropped.
    #[cfg(not(feature = "torch"))]
    #[must_use]
    pub fn with_shared_threads(mut self, other: &Self) -> Self {
        self.net.pool.clone_from(&other.net.pool);
        self
    }

    /// Supply features in profile order. None represents a missing value.
    /// Small CPU networks use a packed single-row kernel. As with different
    /// batch sizes, float32 reduction order can change the last few digits.
    pub fn predict(&self, values: &[Option<f32>]) -> Result<Prediction> {
        self.predict_mixed(values, &[])
    }

    /// Score numeric and text columns in their respective schema order.
    /// Pass the original strings even for [`crate::Schema::hash_buckets`].
    /// The model applies the same hash and pooling as it did in training.
    /// For example, a repeat-purchase classifier with numeric columns
    /// `frequency, recency` and a single hashed `key` takes:
    ///
    /// ```no_run
    /// # fn score(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// let answer = model.predict_mixed(&[Some(2.), Some(13.)], &[Some("0:0")])?;
    /// # Ok(()) }
    /// ```
    ///
    /// Serial native shared models can skip a wide one-hot buffer for
    /// inputs with at most 256 fitted numeric channels and 1–32 categorical
    /// fields. The caller still owns the returned probabilities.
    pub fn predict_mixed(
        &self,
        values: &[Option<f32>],
        categories: &[Option<&str>],
    ) -> Result<Prediction> {
        self.profile
            .output(self.predict_at(Row::new(values, categories), 1.)?, None)
    }

    fn compact(&self) -> Option<&row::RowNetwork> {
        #[cfg(feature = "torch")]
        return self.single.as_ref();
        #[cfg(not(feature = "torch"))]
        Network::compact(&self.profile).then_some(&self.net)
    }

    fn predict_compact(
        &self,
        single: &row::RowNetwork,
        input: &[f32],
        scale: f64,
    ) -> Result<Prediction> {
        let mut raw = [0.; row::MAX_WIDTH];
        let logits = &mut raw[..self.profile.schema.outputs()];
        self.compact_logits(single, input, logits)?;
        Ok(metrics::decode_at(&self.profile, logits, scale))
    }

    fn compact_logits(
        &self,
        single: &row::RowNetwork,
        input: &[f32],
        logits: &mut [f32],
    ) -> Result<()> {
        let width = self.profile.model.width;
        single.forward(
            input,
            &mut [0.; row::MAX_WIDTH][..width],
            &mut [0.; row::MAX_WIDTH][..width],
            logits,
        )
    }

    fn predict_at(&self, row: Row<'_>, scale: f64) -> Result<Prediction> {
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return self.shared_one(row, |scorer, input| scorer.predict(input, None, scale));
        }
        if let Some(single) = self.compact() {
            let mut encoded = [0.; row::MAX_COMPACT_INPUTS];
            let input = &mut encoded[..self.profile.inputs()];
            self.encode(row, input, 1)?;
            return self.predict_compact(single, input, scale);
        }
        let mut input = vec![0.; self.profile.inputs()];
        self.encode(row, &mut input, 1)?;
        let logits = self.net.score(&input, 1)?;
        Ok(metrics::decode_at(&self.profile, &logits, scale))
    }

    /// Score a nonempty numeric batch in input order. A shared ensemble
    /// returns mean probabilities or restored values across its members.
    /// Split larger inputs into bounded batches.
    pub fn predict_batch(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<Prediction>> {
        self.profile
            .outputs_in_target_units(self.predict_rows_unscaled(rows)?)
    }

    fn predict_rows_unscaled(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<Prediction>> {
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return self.shared_rows(rows.iter().map(|row| Row::new(row.as_ref(), &[])), 1.);
        }
        if let [row] = rows {
            return Ok(vec![self.predict_at(Row::new(row.as_ref(), &[]), 1.)?]);
        }
        let logits = self.score(rows)?;
        Ok(self.decode_batch(&logits, 1.))
    }

    /// Predict a nonempty batch with numeric and categorical inputs, in order.
    ///
    /// ```no_run
    /// # fn run(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// use tabrivet::Row;
    /// let candidates = [
    ///     Row::new(&[], &[Some("Ada"), Some("science"), Some("print")]),
    ///     Row::new(&[], &[Some("Ada"), Some("art"), None]),
    /// ];
    /// let scores = model.predict_mixed_batch(&candidates)?;
    /// assert_eq!(scores.len(), candidates.len());
    /// # Ok(()) }
    /// ```
    pub fn predict_mixed_batch(&self, rows: &[Row<'_>]) -> Result<Vec<Prediction>> {
        self.profile
            .outputs_in_target_units(self.predict_batch_at(rows, 1.)?)
    }

    fn predict_batch_at(&self, rows: &[Row<'_>], scale: f64) -> Result<Vec<Prediction>> {
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return self.shared_rows(rows.iter().copied(), scale);
        }
        if let [row] = rows {
            return Ok(vec![self.predict_at(*row, scale)?]);
        }
        let logits = self.score_rows(rows.iter().copied())?;
        Ok(self.decode_batch(&logits, scale))
    }

    fn decode_batch(&self, logits: &[f32], scale: f64) -> Vec<Prediction> {
        logits
            .chunks_exact(self.profile.schema.outputs())
            .map(|row| metrics::decode_at(&self.profile, row, scale))
            .collect()
    }

    fn predict_encoded(&self, batch: &data::Batch, scale: f64) -> Result<Vec<Prediction>> {
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return self.shared_means(row::Inputs::Dense(&batch.x), scale);
        }
        Ok(self.decode_batch(&self.net.logits(batch)?, scale))
    }

    fn score(&self, rows: &[impl AsRef<[Option<f32>]>]) -> Result<Vec<f32>> {
        self.score_rows(rows.iter().map(|row| Row::new(row.as_ref(), &[])))
    }

    pub(crate) fn score_rows<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = Row<'a>>,
    ) -> Result<Vec<f32>> {
        let count = rows.len();
        let inputs = self.encode_batch(rows)?;
        self.net.score(&inputs, count)
    }

    fn encode_batch<'a>(&self, rows: impl ExactSizeIterator<Item = Row<'a>>) -> Result<Vec<f32>> {
        let profile = &self.profile;
        profile.validate_batch(rows.len())?;
        let width = profile.inputs();
        let mut inputs = vec![0.; rows.len() * width];
        for (i, (row, out)) in rows.zip(inputs.chunks_exact_mut(width)).enumerate() {
            self.encode(row, out, i + 1)?;
        }
        Ok(inputs)
    }

    // Same [value spans, missing flags] layout as CSV batches. Write
    // straight into a zeroed model input without placeholder targets.
    fn encode(&self, row: Row<'_>, out: &mut [f32], number: usize) -> Result<()> {
        let (numeric, levels) = out.split_at_mut(self.profile.numeric_width());
        self.encode_numeric(row, numeric, number)?;
        self.profile
            .encode_categories(row.categorical.iter().copied(), levels);
        Ok(())
    }

    // Validate the entire raw row, including hashed fields, even if the
    // caller will project categorical slots directly. `out` starts at zero.
    fn encode_numeric(&self, row: Row<'_>, out: &mut [f32], number: usize) -> Result<()> {
        row.validate(&self.profile, number)?;
        let p = &self.profile;
        let (values, missing) = out.split_at_mut(out.len() - p.columns.len());
        if !p.piecewise_edges.is_empty() {
            for (dest, value) in values
                .iter_mut()
                .zip(p.expanded_values(row.numeric.iter().copied()))
            {
                *dest = value?;
            }
            for (flag, input) in missing.iter_mut().zip(row.numeric) {
                *flag = f32::from(input.is_none());
            }
            return Ok(());
        }
        for ((&input, scale), (value, flag)) in row
            .numeric
            .iter()
            .zip(&p.columns)
            .zip(values.iter_mut().zip(missing))
        {
            if let Some(x) = input {
                *value = scale.normalize(x);
                ensure!(value.is_finite(), "feature overflow after normalization");
            } else {
                *flag = 1.;
            }
        }
        Ok(())
    }

    pub fn evaluate(&self, path: &Path, batch_size: usize) -> Result<Metrics> {
        metrics::evaluate(&self.net, &self.profile, path, batch_size)
    }

    #[cfg(feature = "train")]
    pub(crate) fn batch_logits(&self, batch: &data::Batch) -> Result<Vec<f32>> {
        self.net.logits(batch)
    }

    /// Score a labeled CSV with one explicit weight per row. The column
    /// must be separate from model features and the target. Supply `0` or
    /// `[1e-6, 1e6]`. All rows are checked; at least one must be positive.
    /// Reduction uses one global denominator, even across zero-weight batches.
    ///
    /// Model labels use the usual `f32` precision, weights use `f64`, and
    /// classifiers use logits or shared mean probabilities. Training
    /// weights are never inherited. For
    /// exported probabilities use [`crate::PredictionCsv`]. Ranking uses
    /// equal query weights and does not accept row weights.
    pub fn evaluate_weighted(
        &self,
        path: &Path,
        weight_column: &str,
        batch_size: usize,
    ) -> Result<metrics::WeightedReport> {
        metrics::evaluate_weighted(&self.net, &self.profile, path, weight_column, batch_size)
    }

    /// Score a labeled CSV once, including per-class and probability diagnostics.
    /// Binary ROC AUC and average precision rank raw logits for a single
    /// network or exact `f64` mean probabilities for a shared ensemble.
    /// More than 1,048,576 binary rows require temporary disk for sorted runs.
    pub fn classification_report(
        &self,
        path: &Path,
        batch_size: usize,
    ) -> Result<metrics::ClassificationReport> {
        self.classification_report_with_review(path, batch_size, &[])
    }

    /// Include precision, recall, lift and tie bounds at increasing whole
    /// percentages of the highest class-1 scores (1–100). For example,
    /// `&[5, 10]` checks two binary queues in the same scan and sort as
    /// [`Self::classification_report`]. An empty slice omits the queues.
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

    /// Enable additional diagnostics on the same labeled scan.
    pub fn classification_report_with_options(
        &self,
        path: &Path,
        batch_size: usize,
        options: metrics::ClassificationOptions<'_>,
    ) -> Result<metrics::ClassificationReport> {
        metrics::classification_report(&self.net, &self.profile, path, batch_size, options)
    }

    /// Evaluate a classifier once, both overall and by an unsorted CSV column.
    /// Use an extra metadata column or the raw spelling of a model feature
    /// (e.g. the last page visited). The target cannot be the grouping key.
    /// Set `percentages` to `&[]` to omit binary review budgets.
    ///
    /// See [`crate::GroupedClassificationScores`] for ID and memory limits.
    /// Grouped binary reports spill above 524,288 rows for a shared
    /// ensemble or 1,048,576 rows for a single network.
    /// If the grouping column is already a feature, the model still uses it.
    ///
    /// ```no_run
    /// use tabrivet::{Backend, Predictor};
    /// let model = Predictor::load("best.safetensors".as_ref(), Backend::Cpu)?;
    /// let report = model.grouped_classification_report(
    ///     "examples/msnbc/validation.csv".as_ref(), "lag1", 512, &[],
    /// )?;
    /// println!("Per visitor ↓ {:.5}", report.overall.metrics.score());
    /// println!("Per section ↓ {:.5}", report.mean_group_log_loss);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn grouped_classification_report(
        &self,
        path: &Path,
        group_by: &str,
        batch_size: usize,
        percentages: &[u8],
    ) -> Result<metrics::GroupedClassificationReport> {
        self.grouped_report_at(path, group_by, batch_size, percentages, 1., None)
    }

    fn grouped_report_at(
        &self,
        path: &Path,
        group_by: &str,
        batch_size: usize,
        percentages: &[u8],
        scale: f64,
        calibration_sha256: Option<&str>,
    ) -> Result<metrics::GroupedClassificationReport> {
        let schema = &self.profile.schema;
        ensure!(
            schema.task.is_classification(),
            "grouped evaluation requires a binary or multiclass classifier"
        );
        let mut report = metrics::GroupedClassificationScores::new(schema.classes.unwrap_or(2))?
            .with_review(percentages)?;
        let split = data::grouped_batches(
            path,
            &self.profile,
            batch_size,
            group_by,
            &mut report.index,
            calibration_sha256.is_some(),
            |batch, ids| {
                report
                    .scores
                    .batch(&self.net, &self.profile, batch, Some(ids), scale)
            },
        )?;
        if let Some(excluded) = calibration_sha256 {
            ensure!(
                split.context("missing evaluation fingerprint")?.sha256 != excluded,
                "evaluate on different rows from temperature calibration"
            );
        }
        report.finish()
    }

    /// Compare hit rate, precision, recall, MRR, MAP and NDCG for several
    /// shortlist sizes in one labeled CSV pass. Queries can cross batch
    /// boundaries. See [`crate::ranking::report_scores`] for cutoff limits.
    pub fn ranking_report(
        &self,
        path: &Path,
        batch_size: usize,
        cutoffs: &[usize],
    ) -> Result<ranking::RankingReport> {
        rank::report(&self.profile, path, batch_size, cutoffs, |batch| {
            self.net.logits(batch)
        })
    }

    /// Evaluate the change in validation loss when one source's fitted
    /// channels are zeroed together. This represents the training mean for
    /// a scalar, the training minimum for ramps, or an unseen category.
    pub fn importance(&self, path: &Path, batch_size: usize) -> Result<metrics::Importance> {
        metrics::importance(&self.net, &self.profile, path, batch_size)
    }

    /// Measure how shuffling each input affects the validation score.
    /// Ordinary tasks use a uniform bounded sample. Ranking shuffles only
    /// within each query, including when a query spans scoring batches.
    pub fn permutation_importance(
        &self,
        path: &Path,
        batch_size: usize,
        options: metrics::PermutationOptions,
    ) -> Result<metrics::PermutationImportance> {
        metrics::permutation_importance(&self.net, &self.profile, path, batch_size, options)
    }

    /// Shuffle each requested feature group together. All members, including
    /// missing indicators and encoded categories, come from the same donor row.
    /// Ranking donors always come from the same query. Each group is tested
    /// separately against the same baseline, sample and shuffled row orders.
    ///
    /// Groups may overlap. Use singleton groups for paired comparisons with
    /// individual inputs. Supply 1–1,024 distinct nonempty sets of model
    /// inputs (up to 4,096 names in total) without duplicates within a set.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// let groups: &[&[&str]] = &[&["weight"], &["horsepower"], &["weight", "horsepower"]];
    /// let report = model.grouped_permutation_importance(
    ///     "examples/mpg/validation.csv".as_ref(), 64, Default::default(), groups,
    /// )?;
    /// for g in report.groups {
    ///     println!("{}: {:+.3} mpg", g.features.join(" + "), g.loss_increase);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn grouped_permutation_importance(
        &self,
        path: &Path,
        batch_size: usize,
        options: metrics::PermutationOptions,
        groups: &[&[&str]],
    ) -> Result<metrics::GroupedPermutationImportance> {
        metrics::grouped_permutation_importance(
            &self.net,
            &self.profile,
            path,
            batch_size,
            options,
            groups,
        )
    }

    /// Last hidden layer, before the output head. Compare embeddings only
    /// within one fitted model. Shared ensembles have multiple hidden
    /// vectors per input and cannot supply a single embedding.
    pub fn embed(&self, row: &[Option<f32>]) -> Result<Vec<f32>> {
        self.embed_mixed(row, &[])
    }

    pub fn embed_mixed(
        &self,
        row: &[Option<f32>],
        categories: &[Option<&str>],
    ) -> Result<Vec<f32>> {
        self.require_single()?;
        let mut input = vec![0.; self.profile.inputs()];
        self.encode(Row::new(row, categories), &mut input, 1)?;
        self.net.embed(&input, 1)
    }

    /// Embed numeric, categorical or mixed rows with one batched forward pass.
    pub fn embed_batch(&self, rows: &[Row<'_>]) -> Result<Embeddings> {
        self.require_single()?;
        let inputs = self.encode_batch(rows.iter().copied())?;
        Embeddings::from_flat(
            self.profile.model.width,
            self.net.embed(&inputs, rows.len())?,
        )
    }

    /// Predict directly from this model's last hidden layer. Use the original
    /// float32 vectors, before any normalization for cosine search. The width
    /// check cannot detect an embedding from a different model. Keep the
    /// [`Self::content_sha256`] alongside cached vectors.
    ///
    /// Use this when you need both outputs. For predictions alone prefer
    /// [`Self::predict_mixed_batch`], which need not retain the hidden matrix.
    /// A batch has 1–65,536 rows and at most 64 MiB of embeddings plus logits.
    /// With `torch`, this runs the output layer on the loaded model's device.
    /// Float32 rounding can differ from the packed CPU kernel.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor, rows: &[tabrivet::Row<'_>]) -> anyhow::Result<()> {
    /// let vectors = model.embed_batch(rows)?;
    /// let predictions = model.predict_embeddings(&vectors)?;
    /// assert_eq!(predictions.len(), vectors.shape().0);
    /// # Ok(()) }
    /// ```
    pub fn predict_embeddings(&self, vectors: &Embeddings) -> Result<Vec<Prediction>> {
        self.profile
            .outputs_in_target_units(self.predict_embeddings_at(vectors, 1.)?)
    }

    fn predict_embeddings_at(&self, vectors: &Embeddings, scale: f64) -> Result<Vec<Prediction>> {
        let logits = self.score_embeddings(vectors)?;
        Ok(self.decode_batch(&logits, scale))
    }

    fn score_embeddings(&self, vectors: &Embeddings) -> Result<Vec<f32>> {
        self.check_embeddings(vectors)?;
        self.net.score_embeddings(vectors)
    }

    fn check_embeddings(&self, vectors: &Embeddings) -> Result<()> {
        self.require_single()?;
        let (rows, width) = vectors.shape();
        let p = &self.profile;
        ensure!(
            width == p.model.width,
            "expected embedding width {}, got {width}",
            p.model.width
        );
        p.model.validate_head(&p.schema, rows)
    }

    /// Stream hidden vectors from a CSV without writing an intermediate file.
    /// Each call receives the zero-based offset of the first data row and
    /// the corresponding matrix, in input order. Targets are optional.
    /// Return an error to stop; earlier calls are not rolled back.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// let votes = model.neighbor_classifier(
    ///     "examples/letters/train.csv".as_ref(), Default::default(),
    /// )?;
    /// model.embed_csv_each("examples/letters/validation.csv".as_ref(), 512, |base, rows| {
    ///     votes.index().search_each(&rows, 3, |i, hits| {
    ///         let nearest = votes.reference_labels()[hits[0].0];
    ///         println!("Row {}: closest class {nearest}", base + i as u64);
    ///         Ok(())
    ///     })
    /// })?;
    /// # Ok(()) }
    /// ```
    pub fn embed_csv_each(
        &self,
        input: &Path,
        batch_size: usize,
        mut emit: impl FnMut(u64, Embeddings) -> Result<()>,
    ) -> Result<u64> {
        self.require_single()?;
        let mut base = 0;
        data::batches(input, &self.profile, false, batch_size, |batch| {
            let vectors = self.net.embed(&batch.x, batch.y.len())?;
            emit(
                base,
                Embeddings::from_flat(self.profile.model.width, vectors)?,
            )?;
            base += batch.y.len() as u64;
            Ok(())
        })
    }

    /// Stream one embedding per input row to a new CSV.
    pub fn embed_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        let width = self.profile.model.width;
        storage::atomic(output, false, |file| {
            let mut writer = csv::Writer::from_writer(file);
            writer.write_record((0..width).map(|i| format!("embedding_{i}")))?;
            let rows = self.embed_csv_each(input, batch_size, |_, vectors| {
                for row in vectors.rows() {
                    writer.serialize(row)?;
                }
                Ok(())
            })?;
            writer.flush()?;
            Ok(rows)
        })
    }

    /// Embed one query and scan a CSV of candidates. The catalog needs an
    /// item column, but no labels, group column or precomputed vectors.
    pub fn neighbors_csv(
        &self,
        query: &Path,
        catalog: &Path,
        item: &str,
        k: usize,
        batch_size: usize,
    ) -> Result<Vec<Neighbor>> {
        self.require_single()?;
        let mut top = TopK::new(k)?;
        let mut needle = None;
        data::batches(query, &self.profile, false, 1, |batch| {
            ensure!(needle.is_none(), "expected exactly one query row");
            needle = Some(self.net.embed(&batch.x, 1)?);
            Ok(())
        })?;
        let needle = needle.expect("nonempty query");
        let scale = ranking::norm(&needle)?;
        data::read_batches(
            catalog,
            &self.profile,
            false,
            batch_size,
            Some(data::Keys { group: None, item }),
            |batch| {
                let vectors = self.net.embed(&batch.x, batch.y.len())?;
                for ((_, id), vector) in batch
                    .keys
                    .iter()
                    .zip(vectors.chunks_exact(self.profile.model.width))
                {
                    let score = ranking::cosine(&needle, scale, vector, ranking::norm(vector)?);
                    top.add_with(score, || id.clone())?;
                }
                Ok(())
            },
        )?;
        Ok(top
            .take()
            .into_iter()
            .map(|e| Neighbor {
                item: e.value,
                index: e.index,
                cosine: e.score,
            })
            .collect())
    }

    /// Select the highest scoring k candidates for each sorted group. Uses
    /// the rank score, continuous prediction or binary probability of class 1.
    /// Ties preserve input order. Returns the number of output records.
    pub fn recommend_csv(
        &self,
        input: &Path,
        output: &Path,
        batch_size: usize,
        group: &str,
        item: &str,
        k: usize,
    ) -> Result<u64> {
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return rank::recommend(
                &self.profile,
                input,
                output,
                batch_size,
                (group, item),
                k,
                |batch| {
                    let means = self.shared_means(row::Inputs::Dense(&batch.x), 1.)?;
                    means
                        .into_iter()
                        .enumerate()
                        .map(|(i, mean)| {
                            Ok(match self.profile.output(mean, batch.initial(i))? {
                                Prediction::Regression { prediction } => prediction,
                                Prediction::Classification { probabilities, .. } => {
                                    probabilities[1]
                                }
                                Prediction::Ranking { .. } => {
                                    unreachable!("shared ranking is unsupported")
                                }
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                },
            );
        }
        rank::recommend(
            &self.profile,
            input,
            output,
            batch_size,
            (group, item),
            k,
            |batch| {
                let task = self.profile.schema.task;
                self.net
                    .logits(batch)?
                    .into_iter()
                    .enumerate()
                    .map(move |(i, z)| match task {
                        Task::Binary => Ok(1. / (1. + (-f64::from(z)).exp())),
                        _ => self.profile.schema.restore_output(
                            metrics::scalar(task, self.profile.target, z),
                            batch.initial(i),
                        ),
                    })
                    .collect::<Result<Vec<_>>>()
            },
        )
    }

    /// Write predictions in input order. Refuse to overwrite an existing path.
    pub fn predict_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        self.predict_csv_at(input, output, batch_size, 1.)
    }

    fn predict_csv_at(
        &self,
        input: &Path,
        output: &Path,
        batch_size: usize,
        scale: f64,
    ) -> Result<u64> {
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return self.shared_csv(input, output, batch_size, None, scale);
        }
        storage::atomic(output, false, |file| {
            let mut writer = numeric::NumericWriter::new(file, &self.profile.schema)?;
            let rows = data::batches(input, &self.profile, false, batch_size, |batch| {
                let raw = self.net.logits(batch)?;
                for (i, logits) in raw.chunks_exact(self.profile.schema.outputs()).enumerate() {
                    writer.prediction(&self.profile.output(
                        metrics::decode_at(&self.profile, logits, scale),
                        batch.initial(i),
                    )?)?;
                }
                Ok(())
            })?;
            writer.finish()?;
            Ok(rows)
        })
    }
}
