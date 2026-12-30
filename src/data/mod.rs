//! Training-only statistics, streaming batches and deterministic block shuffling.
//!
//! CSV input needs a header, a consistent field count and valid UTF-8 in
//! **every** field, even unused columns. The reader reuses a 1 MiB decoded
//! record buffer and space for 4,096 field ends. Tabular values are trimmed
//! before parsing. [`CsvFolds`] preserves decoded field contents, including
//! spaces, and requires group IDs to be trimmed already.
//!
//! Enable the `parquet` feature to use an ordered `.parquet.toml` manifest
//! in place of a CSV for scalar training, evaluation and prediction.
//! The projection and its limits are described in `data::parquet`.
//!
//! Use [`describe`] to compare feature distributions, [`inspect`] to check
//! labeled splits and fit a training profile, or [`describe_csv`] to check
//! an incoming file that has no labels. [`vocabulary_csv`] checks the
//! training vocabulary alone, before choosing an encoding or fitting.
mod aligned;
mod baseline;
mod categories;
mod csv;
mod describe;
pub(crate) mod events;
mod folds;
mod groups;
pub mod multi_binary;
mod order;
#[cfg(feature = "parquet")]
pub mod parquet;
mod piecewise;
mod quartiles;
mod ranking_pairs;
mod source_recipe;
#[cfg(test)]
mod tests;
mod weights;

#[cfg(any(feature = "train", test))]
mod epoch;
#[cfg(any(feature = "train", test))]
pub(crate) use epoch::{Epoch, Shuffle};

use crate::config::{Config, MAX_BATCH_BYTES, Model, Schema, TargetScaling, Task, Training};
pub(crate) use aligned::AlignedCsv;
pub use aligned::{FoldExport, FoldPredictions, repeated};
use anyhow::{Context, Result, ensure};
pub use baseline::{
    BaselineReport, BaselineScore, QuerySummary, SplitSummary, baseline, baseline_csv,
};
pub(crate) use categories::validate_value as validate_category;
pub use categories::{
    Vocabulary, VocabularyBound, VocabularyBudgetExceeded, VocabularyColumn,
    VocabularyContribution, VocabularyEncoding, VocabularyReport, VocabularySize, category_bucket,
    vocabulary_csv,
};
pub use csv::infer_features;
pub(crate) use csv::{Decoder, relevance};
use csv::{Record, Rows};
pub use describe::{
    CategoryBucket, CategoryChange, CategoryCounts, CategoryPair, CategoryShift, CategorySummary,
    ColumnSummary, Correlation, Description, NumericSummary, PairShift, RowShift, TargetSummary,
    describe, describe_csv, describe_csv_with_pairs,
};
pub(crate) use folds::GroupCounts;
pub use folds::{
    BinaryBalance, BinaryCoverage, BinaryPlan, ClassCounts, CrossedRole, CrossedSplit,
    CrossedSummary, CsvFolds, CsvTimeFolds, FoldSize, FoldSummary, GroupFolds, LabelAudit,
    LabelCounts, LabelReport, LabelWindow, LinkAudit, LinkedPlan, MissingLink, SharedLinkAudit,
    TimeAxis, TimeOrder, TimeSplit, TimeSummary, TimeUnit, TimeWindow,
};
pub(crate) use groups::{GroupBatch, GroupIndex, grouped_batches};
pub use order::BatchPreview;
pub use piecewise::{NumericInput, PiecewiseEdges, RampAudit, RampColumn};
pub use quartiles::TargetQuartiles;
pub use ranking_pairs::{QueryPreview, RankingPairs};
use serde::{Deserialize, Serialize};
use std::path::Path;
pub use weights::RowWeights;
pub(crate) use weights::parse as parse_weight;

fn parquet_manifest(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".parquet.toml"))
}

#[derive(Default, Clone, Copy)]
struct Moments {
    n: u64,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn add(&mut self, value: f32) {
        if value.is_nan() {
            return;
        }
        self.n += 1;
        let delta = f64::from(value) - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (f64::from(value) - self.mean);
    }

    fn population_std(self) -> Option<f64> {
        (self.n != 0).then(|| (self.m2.max(0.) / self.n as f64).sqrt())
    }

    fn finish(self, name: &str) -> Result<Scale> {
        let std = self
            .population_std()
            .with_context(|| format!("training column {name} has no observed values"))?;
        Ok(Scale {
            mean: self.mean,
            std: if std == 0. { 1. } else { std },
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scale {
    /// Center: mean by default, median for robust regression targets.
    pub mean: f64,
    /// Divisor: population SD by default, rescaled IQR for robust regression.
    /// A constant scale uses 1.
    pub std: f64,
}

impl Scale {
    pub(crate) fn normalize(self, x: f32) -> f32 {
        ((f64::from(x) - self.mean) / self.std) as f32
    }

    pub(crate) fn restore(self, x: f32) -> f64 {
        f64::from(x) * self.std + self.mean
    }
}

/// The same Huber transition expressed in both systems of units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct HuberThreshold {
    /// Absolute residual in fitted target-scale units, used by the optimizer.
    pub delta: f64,
    /// Absolute residual in the target's original units.
    pub cutoff: f64,
}

/// Complete prediction schema, including any fitted categorical levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema: Schema,
    pub model: Model,
    pub columns: Vec<Scale>,
    /// Only columns selected in [`Schema::piecewise_bins`], in feature order.
    /// Their raw moments in `columns` remain available for diagnostics.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub piecewise_edges: Vec<PiecewiseEdges>,
    pub target: Scale,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocabularies: Vec<Vocabulary>,
}

impl Profile {
    /// Number of float32 channels after fitting the input transformation.
    pub fn inputs(&self) -> usize {
        self.numeric_width() + self.vocabularies.iter().map(|v| v.width).sum::<usize>()
    }

    /// Trainable weights and biases for this fitted input width, excluding
    /// optimizer state, preprocessing metadata and inference scratch space.
    pub fn parameter_count(&self) -> usize {
        self.model.parameter_count(&self.schema, self.inputs())
    }

    pub(crate) fn validate_batch(&self, size: usize) -> Result<()> {
        self.model.validate_batch(&self.schema, size)?;
        ensure!(
            size * (self.inputs() + 1 + self.offset_words()) <= MAX_BATCH_BYTES / 4,
            "encoded batch exceeds 64 MiB, reduce batch_size"
        );
        Ok(())
    }

    pub(crate) fn offset_words(&self) -> usize {
        usize::from(self.schema.offset_column.is_some()) * size_of::<Offset>() / size_of::<f32>()
    }

    /// Convert a Huber cutoff using this profile's training divisor. A
    /// difference has no offset, so the target center never enters the
    /// conversion. Returns `None` for training without Huber loss.
    ///
    /// ```
    /// let mut config = tabrivet::Config::load("examples/abalone/regression.yaml".as_ref())?;
    /// config.training.huber_cutoff = Some(1.0); // one ring
    /// let scan = tabrivet::data::inspect(&config)?;
    /// let h = scan.huber.unwrap();
    /// assert_eq!(h.delta, 1.0 / scan.profile.target.std);
    /// // Try another cutoff without reading the CSVs again.
    /// config.training.huber_cutoff = Some(2.0);
    /// let next = scan.profile.huber_threshold(&config.training)?.unwrap();
    /// assert_eq!(next.delta, 2.0 * h.delta);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn huber_threshold(&self, settings: &Training) -> Result<Option<HuberThreshold>> {
        settings.validate_huber(self.schema.task)?;
        ensure!(
            self.schema.target_transform == crate::TargetTransform::Identity
                || (settings.huber_cutoff.is_none() && settings.huber_delta.is_none()),
            "log1p regression requires squared loss"
        );
        let divisor = self.target.std;
        let (delta, cutoff) = if let Some(cutoff) = settings.huber_cutoff {
            (cutoff / divisor, cutoff)
        } else if let Some(delta) = settings.huber_delta {
            (delta, delta * divisor)
        } else {
            return Ok(None);
        };
        ensure!(
            (1e-6..=1e6).contains(&delta) && cutoff.is_finite() && cutoff > 0.,
            "Huber threshold outside bounds: huber_cutoff {cutoff} / target divisor {divisor} must give a delta in [1e-6, 1e6]"
        );
        Ok(Some(HuberThreshold { delta, cutoff }))
    }

    pub(crate) fn validate_training(&self, settings: &Training) -> Result<Option<HuberThreshold>> {
        settings.validate(&self.schema, self.model)?;
        ensure!(
            settings.batch_bytes(self.inputs()) <= MAX_BATCH_BYTES,
            "encoded batch exceeds 64 MiB, reduce batch_size"
        );
        if self.schema.offset_column.is_some() {
            self.validate_batch(settings.batch_size)?;
        }
        self.huber_threshold(settings)
    }

    /// Check another training configuration without scanning the CSV again.
    /// The two payloads have separate 64 MiB limits. Neither measures peak RAM.
    ///
    /// ```
    /// let mut config = tabrivet::Config::load("examples/msnbc/next.yaml".as_ref())?;
    /// let scan = tabrivet::data::inspect(&config)?;
    /// assert_eq!(scan.buffers.shuffle_bytes, 278_528);
    /// config.training.shuffle_batches = 32;
    /// let larger = scan.profile.training_buffers(&config.training)?;
    /// assert_eq!(larger.shuffle_bytes, 557_056);
    /// assert_eq!(larger.batch_bytes, scan.buffers.batch_bytes);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn training_buffers(&self, settings: &Training) -> Result<TrainingBuffers> {
        self.validate()?;
        self.validate_training(settings)?;
        Ok(TrainingBuffers::new(self, settings))
    }

    // Advance even on an unseen value. The shuffle needs one slot per
    // source column; dense and sparse inference need only the active IDs.
    fn category_slots<'a>(
        &self,
        mut offset: usize,
        values: impl Iterator<Item = Option<&'a str>>,
    ) -> impl Iterator<Item = Option<usize>> {
        self.vocabularies
            .iter()
            .zip(values)
            .map(move |(vocab, value)| {
                let column = vocab.slot(value).map(|id| offset + id);
                offset += vocab.width;
                column
            })
    }

    pub(crate) fn category_indices<'a>(
        &self,
        offset: usize,
        values: impl Iterator<Item = Option<&'a str>>,
    ) -> impl Iterator<Item = usize> {
        self.category_slots(offset, values).flatten()
    }

    pub(crate) fn encode_categories<'a>(
        &self,
        values: impl Iterator<Item = Option<&'a str>>,
        out: &mut [f32],
    ) {
        for column in self.category_indices(0, values) {
            out[column] = 1.;
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.model.validate(&self.schema)?;
        ensure!(
            self.columns.len() == self.schema.features.len(),
            "mismatched normalization schema"
        );
        ensure!(
            self.vocabularies.len() == self.schema.categorical.len(),
            "mismatched categorical schema"
        );
        Vocabulary::validate_all(&self.vocabularies, &self.schema)?;
        self.validate_edges()?;
        self.model.validate_inputs(&self.schema, self.inputs())?;
        for s in self.columns.iter().chain([&self.target]) {
            ensure!(
                s.mean.is_finite() && s.std.is_finite() && s.std > 0.,
                "invalid normalization statistics"
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub rows: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub groups: Option<u64>,
    /// For file-backed splits, the CSV byte digest or the digest of the
    /// ordered Parquet projection and complete shard digests.
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inputs {
    pub train: Dataset,
    pub validation: Dataset,
}

impl Inputs {
    /// Check the recorded identities without opening either data file.
    pub(crate) fn validate_record(&self, task: Task, epoch_limit: u32) -> Result<()> {
        ensure!(
            self.train.rows > 0
                && self.validation.rows > 0
                && self.train.rows.checked_mul(epoch_limit.into()).is_some(),
            "invalid input sizes"
        );
        let ranking = task == Task::Ranking;
        for split in [&self.train, &self.validation] {
            ensure!(
                split.sha256.len() == 64
                    && split
                        .sha256
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                "invalid dataset fingerprint"
            );
            ensure!(
                match split.groups {
                    Some(n) => ranking && (1..=split.rows).contains(&n),
                    None => !ranking,
                },
                "invalid dataset group count"
            );
        }
        ensure!(
            self.train.sha256 != self.validation.sha256,
            "identical checkpoint splits"
        );
        Ok(())
    }
}

/// Maximum logical input storage for training, before accounting for short
/// blocks and batches. Excludes weights, activations, allocator and process costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TrainingBuffers {
    /// Maximum records per block. For ranking each query can fill one batch.
    pub shuffle_rows: usize,
    /// Raw numbers, categorical slots, labels, optional weights and row IDs or query ranges.
    pub shuffle_bytes: usize,
    /// Largest valid `shuffle_batches` at this `batch_size` and input schema.
    pub max_shuffle_batches: usize,
    /// One expanded float32 minibatch, including labels and optional weights.
    pub batch_bytes: usize,
}

impl TrainingBuffers {
    pub(crate) fn new(profile: &Profile, settings: &Training) -> Self {
        Self {
            shuffle_rows: settings.batch_size * settings.shuffle_batches,
            shuffle_bytes: settings.shuffle_batch_bytes(&profile.schema) * settings.shuffle_batches,
            max_shuffle_batches: settings.max_shuffle_batches(&profile.schema),
            batch_bytes: settings.batch_bytes(profile.inputs()),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Inspection {
    pub profile: Profile,
    pub inputs: Inputs,
    /// Input budgets for this recipe, separate from measured process memory.
    pub buffers: TrainingBuffers,
    /// Training weight distribution, only when a weight column is configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_weights: Option<RowWeights>,
    /// Training queries and loss comparisons, only for ranking.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ranking_pairs: Option<RankingPairs>,
    /// Only present when estimating a new robust regression transform.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_quartiles: Option<TargetQuartiles>,
    /// Temporary file payload for numeric knots. Zero for in-memory fits;
    /// omitted when no piecewise inputs were fitted or the profile was frozen.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub piecewise_spill_bytes: Option<u64>,
    /// The Huber transition on the fitted or frozen target scale.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub huber: Option<HuberThreshold>,
}

impl Inspection {
    /// Which records belong to this physical batch? A zero-weight batch
    /// consumes rows without updating the model. Epoch and batch numbers
    /// start at 1. Returned IDs start at 0, excluding the CSV header.
    ///
    /// Reconstructs just one block's permutation without reading the CSV or
    /// fitting a model. Assumes the same file order as at inspection. This
    /// previews the schedule even if early stopping would end training sooner.
    /// For ranking, use [`Self::preview_query`] with the actual group keys.
    ///
    /// ```
    /// let c = tabrivet::Config::load("examples/bikes/poisson.yaml".as_ref())?;
    /// let scan = tabrivet::data::inspect(&c)?;
    /// let last = scan.preview_batch(&c.training, 1, 18)?;
    /// assert_eq!(last.block_rows, 547);
    /// assert_eq!(last.row_ids.len(), 3);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn preview_batch(
        &self,
        settings: &Training,
        epoch: u32,
        batch: u64,
    ) -> Result<BatchPreview> {
        ensure!(
            self.profile.schema.group.is_none(),
            "batch preview requires ungrouped rows; use query preview for ranking"
        );
        let buffers = self.profile.training_buffers(settings)?;
        ensure!(
            (1..=settings.epochs).contains(&epoch),
            "epoch must be in 1..={}",
            settings.epochs
        );
        BatchPreview::new(
            self.inputs.train.rows,
            settings.batch_size,
            buffers.shuffle_rows,
            settings.seed,
            epoch,
            batch,
        )
    }
}

/// Check every row, keeping memory independent of the number of records.
pub fn inspect(config: &Config) -> Result<Inspection> {
    inspect_with(config, None, |_, _| Ok(()))
}

/// Validate a fine-tuning split against the saved preprocessing. This checks
/// compatibility before scanning and never fits a replacement vocabulary.
pub fn inspect_from(config: &Config, profile: &Profile) -> Result<Inspection> {
    inspect_with(config, Some(profile), |_, _| Ok(()))
}

pub(crate) fn inspect_with(
    config: &Config,
    frozen: Option<&Profile>,
    mut progress: impl FnMut(&str, u64) -> Result<()>,
) -> Result<Inspection> {
    config.validate()?;
    let frozen_huber = if let Some(profile) = frozen {
        ensure!(
            profile.schema == config.schema && profile.model == config.model,
            "warm-start schema or model differs"
        );
        profile.validate()?;
        profile.validate_training(&config.training)?
    } else {
        None
    };
    progress("training", 0)?;
    let schema = &config.schema;
    let mut stats = vec![Moments::default(); schema.features.len()];
    let mut knots = (frozen.is_none() && !schema.piecewise_bins.is_empty())
        .then(|| piecewise::fit::Fitter::new(schema));
    let mut counts = categories::Counts::new(schema);
    let mut target = Moments::default();
    let mut labels: Option<quartiles::Labels> = (frozen.is_none()
        && schema.target_scaling == TargetScaling::Robust)
        .then(quartiles::Labels::new);
    let mut seen = vec![false; schema.classes.unwrap_or(2)];
    let column = config.training.weight_column.as_deref();
    let mut weights = column.map(|name| weights::Scan::new(name, schema));
    let mut rows =
        Rows::training(&config.data.train, schema, column, true).context("training header")?;
    let mut validation_rows =
        Rows::scan(&config.data.validation, schema).context("validation header")?;
    // A merge of two sorted streams catches shared queries with O(1) keys.
    let mut validation_available =
        schema.group.is_some() && validation_rows.next().context("validation CSV")?.is_some();
    let mut pairs = schema
        .group
        .as_ref()
        .map(|_| ranking_pairs::Counter::default());
    while let Some(row) = rows.next().context("training CSV")? {
        if let Some(scan) = &mut weights {
            scan.observe(row.weight.expect("training column"), row.label);
        }
        if row.new_group {
            while validation_available && validation_rows.current_group() < row.group {
                validation_available = validation_rows.next().context("validation CSV")?.is_some();
                if validation_rows.count.is_multiple_of(65536) {
                    progress("validation", validation_rows.count)?;
                }
            }
            ensure!(
                !validation_available || validation_rows.current_group() != row.group,
                "a query group appears in both training and validation"
            );
        }
        if let Some(counter) = &mut pairs {
            if row.new_group {
                counter.close()?;
            }
            counter.push(row.label, config.training.batch_size)?;
        }
        if let Some(profile) = frozen {
            ensure!(
                profile
                    .numeric_inputs()
                    .zip(row.values)
                    .all(|(input, &x)| x.is_nan()
                        || input.edges.is_some()
                        || input.scale.normalize(x).is_finite()),
                "feature overflow with warm-start normalization"
            );
            ensure!(
                profile.target.normalize(row.fit_label).is_finite(),
                "target overflow with warm-start normalization"
            );
        } else {
            for (moment, &x) in stats.iter_mut().zip(row.values) {
                moment.add(x);
            }
            if let Some(knots) = &mut knots {
                knots.push(row.values)?;
            }
            counts.observe(row.categories())?;
            if schema.task.is_classification() {
                seen[row.label as usize] = true;
            }
            if let Some(labels) = &mut labels {
                labels.push(row.fit_label)?;
            } else {
                target.add(row.fit_label);
            }
        }
        if rows.count.is_multiple_of(65536) {
            progress("training", rows.count)?;
        }
    }
    ensure!(rows.count > 0, "empty training data");
    let row_weights = weights.map(weights::Scan::finish).transpose()?;
    let ranking_pairs = pairs.map(ranking_pairs::Counter::finish).transpose()?;
    ensure!(
        frozen.is_some() || !schema.task.is_classification() || seen.iter().all(|x| *x),
        "every declared class must occur in training"
    );
    let mut shards = std::collections::BTreeSet::new();
    let train = rows.split(&mut shards)?;
    let target_quartiles = labels
        .map(|labels| labels.finish(train.rows, |n| progress("target quartiles", n)))
        .transpose()?;
    let mut piecewise_spill_bytes = None;
    let (profile, huber) = if let Some(profile) = frozen {
        (profile.clone(), frozen_huber)
    } else {
        let columns = stats
            .into_iter()
            .zip(&schema.features)
            .map(|(s, n)| s.finish(n))
            .collect::<Result<Vec<_>>>()?;
        let target = if let Some(quartiles) = target_quartiles {
            quartiles.scale()
        } else if matches!(
            schema.task,
            Task::Regression | Task::Quantile | Task::Poisson
        ) {
            target.finish(&schema.target)?
        } else {
            Scale { mean: 0., std: 1. }
        };
        let piecewise_edges = if let Some(knots) = knots {
            let (edges, bytes) = knots.finish(|n| progress("numeric quantiles", n))?;
            piecewise_spill_bytes = Some(bytes);
            edges
        } else {
            vec![]
        };
        let profile = Profile {
            schema: schema.clone(),
            model: config.model,
            columns,
            piecewise_edges,
            target,
            vocabularies: counts.finish(schema.min_frequency.unwrap_or(1)),
        };
        profile.validate()?;
        let huber = profile.validate_training(&config.training)?;
        (profile, huber)
    };
    progress("validation", 0)?;
    let auc = config.training.selection_metric == crate::SelectionMetric::RocAuc;
    let mut support = [false; 2];
    while (schema.group.is_none() || validation_available)
        && let Some(row) = validation_rows.next().context("validation CSV")?
    {
        if auc {
            support[row.label as usize] = true;
        }
        if validation_rows.count.is_multiple_of(65536) {
            progress("validation", validation_rows.count)?;
        }
    }
    ensure!(validation_rows.count > 0, "empty validation data");
    ensure!(
        !auc || support == [true, true],
        "ROC AUC is undefined with one validation class; supply both labels or use log loss"
    );
    let validation = validation_rows.split(&mut shards)?;
    ensure!(
        train.sha256 != validation.sha256,
        "training and validation have identical contents"
    );
    Ok(Inspection {
        buffers: TrainingBuffers::new(&profile, &config.training),
        row_weights,
        ranking_pairs,
        profile,
        inputs: Inputs { train, validation },
        target_quartiles,
        piecewise_spill_bytes,
        huber,
    })
}

/// A committed cursor addresses a block and a prefix of its shuffled order.
/// Reading ahead never changes the saved cursor.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cursor {
    /// Byte offset for CSV; packed shard, group and row for Parquet.
    /// Zero is reserved for the start of an untouched epoch.
    pub offset: u64,
    pub block_start: u64,
    pub consumed: usize,
}

impl Cursor {
    pub fn rows(self) -> u64 {
        self.block_start + self.consumed as u64
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Offset {
    pub initial: f64,
    pub actual: f64,
}

#[derive(Default)]
pub(crate) struct Batch {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    /// Scoring only; training packs the already aligned difference.
    pub offsets: Vec<Offset>,
    /// Empty when the recipe has no weight column or when scoring.
    pub weights: Vec<f32>,
    pub new_group: Vec<bool>,
    pub keys: Vec<(String, String)>,
}

impl Batch {
    pub fn initial(&self, i: usize) -> Option<f64> {
        self.offsets.get(i).map(|o| o.initial)
    }

    pub fn actual(&self, i: usize) -> f64 {
        self.offsets
            .get(i)
            .map_or_else(|| f64::from(self.y[i]), |o| o.actual)
    }

    fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.offsets.clear();
        self.weights.clear();
        self.new_group.clear();
        self.keys.clear();
    }

    pub(crate) fn append(&mut self, profile: &Profile, values: &[f32], target: f32) -> Result<()> {
        if profile.piecewise_edges.is_empty() {
            for (s, &v) in profile.columns.iter().zip(values) {
                let value = if v.is_nan() { 0. } else { s.normalize(v) };
                ensure!(value.is_finite(), "feature overflow after normalization");
                self.x.push(value);
            }
        } else {
            let raw = values.iter().map(|&v| (!v.is_nan()).then_some(v));
            for value in profile.expanded_values(raw) {
                self.x.push(value?);
            }
        }
        self.x.extend(values.iter().map(|x| f32::from(x.is_nan())));
        self.y.push(target);
        Ok(())
    }

    fn append_record(&mut self, profile: &Profile, row: &Record<'_>) -> Result<()> {
        self.append(profile, row.values, row.label)?;
        if let Some(offset) = row.offset {
            self.offsets.push(offset);
        }
        if !profile.vocabularies.is_empty() {
            let start = self.x.len();
            let categories = profile.vocabularies.iter().map(|v| v.width).sum::<usize>();
            self.x.resize(start + categories, 0.);
            profile.encode_categories(row.categories().map(Some), &mut self.x[start..]);
        }
        Ok(())
    }
}

pub(crate) fn batches(
    path: &Path,
    profile: &Profile,
    labeled: bool,
    size: usize,
    consume: impl FnMut(&Batch) -> Result<()>,
) -> Result<u64> {
    read_batches(path, profile, labeled, size, None, consume)
}

#[derive(Clone, Copy)]
pub(crate) struct Keys<'a> {
    pub group: Option<&'a str>,
    pub item: &'a str,
}

pub(crate) fn read_batches(
    path: &Path,
    profile: &Profile,
    labeled: bool,
    size: usize,
    keys: Option<Keys<'_>>,
    consume: impl FnMut(&Batch) -> Result<()>,
) -> Result<u64> {
    profile.validate_batch(size)?;
    let mut rows = Rows::create(path, &profile.schema, labeled, false, keys)?;
    fill_batches(&mut rows, profile, size, keys.is_some(), labeled, consume)?;
    Ok(rows.count)
}

/// Establish the identity of a calibration split. CSV hashes the same
/// stream; a projected scan additionally verifies the complete shards.
pub(crate) fn scan_batches(
    path: &Path,
    profile: &Profile,
    size: usize,
    consume: impl FnMut(&Batch) -> Result<()>,
) -> Result<Dataset> {
    profile.validate_batch(size)?;
    let mut rows = Rows::scan(path, &profile.schema)?;
    fill_batches(&mut rows, profile, size, false, true, consume)?;
    rows.dataset()
}

/// Attach one strict CSV column to labeled batches without changing the
/// model inputs, retaining strings or putting report data in training buffers.
pub(crate) fn column_batches<T>(
    input: &Path,
    profile: &Profile,
    size: usize,
    (role, column): (&str, &str),
    hash: bool,
    mut parse: impl FnMut(u64, &str) -> Result<T>,
    mut emit: impl FnMut(&Batch, &[T]) -> Result<()>,
) -> Result<Option<Dataset>> {
    profile.validate_batch(size)?;
    let csv = Decoder::open_strict(input, hash)?;
    let index = *csv
        .1
        .get(column)
        .with_context(|| format!("missing CSV {role} column {column}"))?;
    let mut rows = Rows::from_csv(csv, &profile.schema, true, None, None)?;
    let mut batch = Batch::default();
    let mut values = Vec::new();
    let mut number = 0;
    while let Some(row) = rows.next()? {
        number += 1;
        values.push(parse(number, row.fields.raw_field(index))?);
        batch.append_record(profile, &row)?;
        if values.len() == size {
            emit(&batch, &values)?;
            batch.clear();
            values.clear();
        }
    }
    if !values.is_empty() {
        emit(&batch, &values)?;
    }
    ensure!(number > 0, "CSV contains no data rows");
    hash.then(|| rows.dataset()).transpose()
}

fn fill_batches(
    rows: &mut Rows<'_>,
    profile: &Profile,
    size: usize,
    keys: bool,
    labeled: bool,
    mut consume: impl FnMut(&Batch) -> Result<()>,
) -> Result<()> {
    let mut batch = Batch::default();
    while let Some(row) = rows.next()? {
        batch.append_record(profile, &row)?;
        if keys {
            batch.keys.push((row.group.to_owned(), row.item.to_owned()));
        } else if labeled && profile.schema.group.is_some() {
            batch.new_group.push(row.new_group);
        }
        if batch.y.len() == size {
            consume(&batch)?;
            batch.clear();
        }
    }
    if !batch.y.is_empty() {
        consume(&batch)?;
    }
    ensure!(rows.count > 0, "CSV contains no data rows");
    Ok(())
}
