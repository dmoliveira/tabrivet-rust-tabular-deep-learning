//! Versioned YAML and TOML experiments. Unknown fields are errors.
mod dataset;
mod stopping;
pub use dataset::dataset_path;
pub use stopping::StoppingPreview;
pub(crate) use stopping::StoppingRule;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::device::Backend;

pub const FORMAT: u32 = 1;
pub const MAX_FEATURES: usize = 1024;
/// Total requested hash buckets across all categorical inputs in one schema.
pub const MAX_HASH_BUCKETS: usize = 4096;
/// Total requested numeric intervals, before merging equal quantiles.
pub const MAX_PIECEWISE_BINS: usize = 1024;
/// The limit also bounds the number of open temporary quantile files.
pub const MAX_PIECEWISE_COLUMNS: usize = 32;
pub(crate) const MAX_PARAMETERS: usize = 2_000_000;
pub(crate) const MAX_BATCH_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_CLASSES: usize = 256;
pub(crate) const MAX_GRID: usize = 256;

pub(crate) fn distinct<T: PartialEq>(name: &str, axis: &[T]) -> Result<()> {
    ensure!(!axis.is_empty(), "{name} cannot be empty");
    ensure!(axis.len() <= MAX_GRID, "grid exceeds {MAX_GRID} fits");
    for (i, v) in axis.iter().enumerate() {
        ensure!(!axis[..i].contains(v), "duplicate {name} value");
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
/// Prediction objective and interpretation of the target column.
pub enum Task {
    /// A finite continuous value in the input table's units.
    Regression,
    /// Expected event count with a log link and Poisson loss.
    Poisson,
    /// A conditional quantile of a continuous target, trained with pinball loss.
    Quantile,
    /// Class zero or one, represented by one output logit.
    Binary,
    /// Contiguous label IDs from zero to the declared class count minus one.
    Multiclass,
    /// Pairwise relevance within a query, selected by macro NDCG@10.
    Ranking,
}

impl Task {
    pub fn is_classification(self) -> bool {
        matches!(self, Self::Binary | Self::Multiclass)
    }

    /// Name of the loss minimized by [`crate::Metrics::score`].
    pub fn selection_metric(self) -> &'static str {
        match self {
            Self::Binary | Self::Multiclass => "log_loss",
            Self::Regression => "rmse",
            Self::Poisson => "mean_deviance",
            Self::Quantile => "pinball",
            Self::Ranking => "1 - ndcg_at_10",
        }
    }
}

/// Criterion for replacing a validation checkpoint.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionMetric {
    #[default]
    TaskDefault,
    /// Maximize exact binary ROC AUC on validation rows.
    RocAuc,
}

impl SelectionMetric {
    pub fn loss_name(self, schema: &Schema) -> &'static str {
        match self {
            Self::TaskDefault if schema.target_transform == TargetTransform::Log1p => "log1p_rmse",
            Self::TaskDefault => schema.task.selection_metric(),
            Self::RocAuc => "1 - roc_auc",
        }
    }

    pub(crate) fn check(self, auc: Option<f64>) -> Result<()> {
        ensure!(
            match self {
                Self::TaskDefault => auc.is_none(),
                Self::RocAuc => auc.is_some_and(|a| (0.0..=1.).contains(&a)),
            },
            "missing or inconsistent validation ROC AUC"
        );
        Ok(())
    }
}

/// How RankNet weights the selected unequal-grade pairs in one training query.
/// Neither mode changes pair sampling or prediction. Validation uses NDCG@10.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum RankWeighting {
    /// Give every selected pair equal weight.
    #[default]
    Uniform,
    /// Weight by the absolute change in NDCG@10 if the two positions swap.
    /// If no sampled pair reaches the first ten, use uniform weights.
    #[serde(rename = "ndcg_at_10")]
    #[value(name = "ndcg-at-10", alias = "ndcg_at_10")]
    NdcgAt10,
}

/// Fixed transform before fitting the affine target scale. `Log1p` uses
/// a strict nonnegative amount domain in both directions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TargetTransform {
    #[default]
    Identity,
    Log1p,
}

impl TargetTransform {
    pub(crate) fn forward(self, y: f32) -> f32 {
        match self {
            Self::Identity => y,
            Self::Log1p => f64::from(y).ln_1p() as f32,
        }
    }

    /// Convert an unscaled model prediction to the input target's units.
    pub fn inverse(self, prediction: f64) -> Result<f64> {
        let amount = match self {
            Self::Identity => prediction,
            Self::Log1p => {
                ensure!(
                    prediction >= 0.,
                    "log1p prediction is outside the nonnegative amount domain"
                );
                prediction.exp_m1()
            }
        };
        ensure!(amount.is_finite(), "non-finite inverse target prediction");
        Ok(amount)
    }
}

/// Affine transform fitted to training labels for point regression.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum TargetScaling {
    /// Center at the mean and divide by the population standard deviation.
    #[default]
    Standard,
    /// Center at the median and divide by the normal-consistent interquartile range.
    Robust,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Schema {
    pub task: Task,
    pub target: String,
    #[serde(default)]
    pub features: Vec<String>,
    /// Replace selected numeric z-scores with clipped linear ramps.
    /// Request 2–64 intervals per column in `features`, at most
    /// [`MAX_PIECEWISE_COLUMNS`] columns and [`MAX_PIECEWISE_BINS`] intervals.
    /// Fit quantile edges on observed training values only. See
    /// [`crate::data::Profile::numeric_inputs`] for the resulting layout.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "column_counts"
    )]
    pub piecewise_bins: BTreeMap<String, usize>,
    /// Required only for contiguous, zero-based multiclass targets.
    pub classes: Option<usize>,
    /// Text columns whose vocabularies are fitted on the training split only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub categorical: Vec<String>,
    /// Bound selected categorical vocabularies by hashing before counting.
    /// Keys must be in `categorical`. Each column uses its own bucket space.
    /// Counts must be positive and sum to at most [`MAX_HASH_BUCKETS`].
    /// See [`crate::data::category_bucket`] for the stable mapping.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "column_counts"
    )]
    pub hash_buckets: BTreeMap<String, usize>,
    /// Pool levels (or buckets) seen fewer times than this threshold (default 1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_frequency: Option<u32>,
    /// Sorted query identifier. Never fed into the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Probability in (0,1), required only for quantile regression.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantile: Option<f64>,
    /// Regression only. The fitted transform is frozen in the saved model.
    #[serde(default, skip_serializing_if = "zero")]
    pub target_scaling: TargetScaling,
    #[serde(default, skip_serializing_if = "zero")]
    pub target_transform: TargetTransform,
    /// Known baseline supplied separately on every row, including inference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_column: Option<String>,
}

// Duplicate names must not silently change the fitted encoding on reload.
pub(crate) fn column_counts<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, usize>, D::Error> {
    struct Counts;
    impl<'de> serde::de::Visitor<'de> for Counts {
        type Value = BTreeMap<String, usize>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a map of column names to integer counts")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut fields: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((key, value)) = fields.next_entry()? {
                if out.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate encoding column"));
                }
            }
            Ok(out)
        }
    }
    deserializer.deserialize_map(Counts)
}

impl Schema {
    /// Start with named numeric columns. Add categorical columns or task options
    /// before passing this schema to [`Config::new`].
    pub fn new(task: Task, target: impl Into<String>, features: Vec<String>) -> Self {
        Self {
            task,
            target: target.into(),
            features,
            piecewise_bins: BTreeMap::new(),
            classes: None,
            categorical: Vec::new(),
            hash_buckets: BTreeMap::new(),
            min_frequency: None,
            group: None,
            quantile: None,
            target_scaling: TargetScaling::Standard,
            target_transform: TargetTransform::Identity,
            offset_column: None,
        }
    }

    /// Raw neural output width. A binary output expands to two probabilities.
    pub fn outputs(&self) -> usize {
        self.classes.unwrap_or(1)
    }

    fn columns(&self) -> impl Iterator<Item = &String> {
        std::iter::once(&self.target)
            .chain(&self.group)
            .chain(&self.offset_column)
            .chain(&self.features)
            .chain(&self.categorical)
    }

    pub(crate) fn validate_name(name: &str) -> Result<()> {
        ensure!(
            !name.is_empty()
                && name.len() <= 256
                && name.trim() == name
                && !name.contains(char::is_control),
            "column names must be nonempty, trimmed and at most 256 bytes"
        );
        Ok(())
    }

    pub(crate) fn validate_weight_column(&self, name: &str) -> Result<()> {
        ensure!(
            self.task != Task::Ranking,
            "weight_column is unsupported for ranking"
        );
        Self::validate_name(name)?;
        ensure!(
            !self.columns().any(|s| s == name),
            "weight_column {name} must be separate from features and target"
        );
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.offset_column.is_none()
                || (self.task == Task::Regression
                    && self.target_transform == TargetTransform::Identity),
            "offset_column requires point regression with identity target_transform"
        );
        ensure!(
            self.target_transform == TargetTransform::Identity || self.task == Task::Regression,
            "log1p target_transform requires point regression"
        );
        ensure!(
            self.target_scaling == TargetScaling::Standard || self.task == Task::Regression,
            "robust target_scaling requires regression"
        );
        match self.task {
            Task::Multiclass => ensure!(
                matches!(self.classes, Some(3..=MAX_CLASSES)),
                "multiclass requires classes between 3 and {MAX_CLASSES}"
            ),
            _ => ensure!(
                self.classes.is_none(),
                "classes is only valid for multiclass"
            ),
        }
        ensure!(
            (self.task == Task::Ranking) == self.group.is_some(),
            "group is required only for ranking"
        );
        ensure!(
            match (self.task, self.quantile) {
                (Task::Quantile, Some(q)) => q > 0. && q < 1.,
                (Task::Quantile, None) | (_, Some(_)) => false,
                _ => true,
            },
            "quantile requires a probability in (0, 1) and task = quantile"
        );
        if let Some(n) = self.min_frequency {
            ensure!(
                n > 0 && !self.categorical.is_empty(),
                "min_frequency needs categorical features and a positive count"
            );
        }
        ensure!(
            (1..=MAX_FEATURES).contains(&(self.features.len() + self.categorical.len())),
            "provide 1 to {MAX_FEATURES} feature names"
        );
        let mut seen = HashSet::new();
        for name in self.columns() {
            Self::validate_name(name)?;
            ensure!(
                seen.insert(name),
                "duplicate feature or target leakage: {name}"
            );
        }
        ensure!(
            self.piecewise_bins.len() <= MAX_PIECEWISE_COLUMNS,
            "piecewise_bins supports at most {MAX_PIECEWISE_COLUMNS} columns"
        );
        let mut remaining = MAX_PIECEWISE_BINS;
        for (name, &bins) in &self.piecewise_bins {
            ensure!(
                self.features.contains(name),
                "piecewise_bins needs a numeric input: {name}"
            );
            ensure!(
                (2..=64).contains(&bins) && bins <= remaining,
                "piecewise_bins requires 2..64 intervals per column totaling at most {MAX_PIECEWISE_BINS}"
            );
            remaining -= bins;
        }
        let mut remaining = MAX_HASH_BUCKETS;
        for (name, &count) in &self.hash_buckets {
            ensure!(
                self.categorical.contains(name),
                "hash_buckets needs a categorical input: {name}"
            );
            ensure!(
                (1..=remaining).contains(&count),
                "hash_buckets requires positive counts totaling at most {MAX_HASH_BUCKETS}"
            );
            remaining -= count;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Data {
    pub train: PathBuf,
    pub validation: PathBuf,
}

impl Data {
    pub(crate) fn resolve(&mut self, base: &Path) -> Result<()> {
        self.train = resolve_csv(base, &self.train)?;
        self.validation = resolve_csv(base, &self.validation)?;
        // Different path spellings can still resolve to the same file.
        ensure!(
            self.train != self.validation,
            "training and validation require different files"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Model {
    pub width: usize,
    pub blocks: usize,
    /// One ordinary network (default), or 2–32 jointly trained members for
    /// regression, binary or multiclass prediction on native CPU. Members
    /// learn individual input scales and output heads, sharing hidden weights.
    /// Training averages losses; prediction averages values or probabilities.
    #[serde(skip_serializing_if = "single_member")]
    pub shared_members: usize,
}

// Preserve the exact v1 metadata and content digests of single networks.
fn single_member(members: &usize) -> bool {
    *members == 1
}

impl Default for Model {
    fn default() -> Self {
        Self {
            width: 32,
            blocks: 1,
            shared_members: 1,
        }
    }
}

impl Model {
    pub fn validate(&self, schema: &Schema) -> Result<()> {
        schema.validate()?;
        let w = self.width;
        ensure!(
            (1..=1024).contains(&w) && self.blocks <= 8,
            "model width must be 1..1024 and blocks 0..8"
        );
        ensure!(
            (1..=32).contains(&self.shared_members),
            "model.shared_members must be 1..32"
        );
        if self.shared_members > 1 {
            ensure!(
                schema.task == Task::Regression || schema.task.is_classification(),
                "shared_members requires point regression or classification"
            );
            ensure!(
                !cfg!(feature = "torch"),
                "shared_members requires the native CPU build without the torch feature"
            );
        }
        // Each number needs at least one value and one flag. Only the
        // training scan knows how many distinct knots and categories survive.
        self.validate_inputs(schema, 2 * schema.features.len())
    }

    pub(crate) fn parameter_count(&self, schema: &Schema, inputs: usize) -> usize {
        let w = self.width;
        let factors = if self.shared_members > 1 { inputs } else { 0 };
        (inputs + 1) * w
            + self.blocks * (w + 1) * w
            + self.shared_members * ((w + 1) * schema.outputs() + factors)
    }

    pub(crate) fn validate_inputs(&self, schema: &Schema, inputs: usize) -> Result<()> {
        ensure!(
            self.parameter_count(schema, inputs) <= MAX_PARAMETERS,
            "model exceeds the {MAX_PARAMETERS} parameter limit, reduce width or blocks"
        );
        Ok(())
    }

    // Bound inputs and activations separately. CSR callers check the actual
    // pairs and offsets in place of the dense input estimate.
    pub(crate) fn validate_batch(&self, schema: &Schema, size: usize) -> Result<()> {
        self.validate_activations(schema, size)?;
        ensure!(
            size * (2 * schema.features.len() + 1) <= MAX_BATCH_BYTES / 4,
            "batch inputs exceed 64 MiB, reduce batch_size"
        );
        Ok(())
    }

    pub(crate) fn validate_activations(&self, schema: &Schema, size: usize) -> Result<()> {
        self.validate_vectors(schema, size, self.blocks + 1)
    }

    pub(crate) fn validate_head(&self, schema: &Schema, size: usize) -> Result<()> {
        // An already computed embedding and the output logits are the only
        // layers involved, regardless of the depth of the original network.
        self.validate_vectors(schema, size, 1)
    }

    fn validate_vectors(&self, schema: &Schema, size: usize, hidden: usize) -> Result<()> {
        ensure!((1..=65_536).contains(&size), "batch_size must be 1..65536");
        let activations = size * (self.width * hidden + schema.outputs());
        ensure!(
            activations <= MAX_BATCH_BYTES / 4,
            "reduce batch_size or model size to fit activation limits"
        );
        Ok(())
    }
}

// Omit disabled options so default recipes retain their v1 checkpoint identity.
pub(crate) fn zero<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Training {
    /// Total passes over the training data before stopping.
    pub epochs: u32,
    /// Rows per physical batch, or the maximum size of one ranking query.
    pub batch_size: usize,
    /// Number of batches (whole queries for ranking) per packed shuffle block.
    pub shuffle_batches: usize,
    /// Peak AdamW learning rate. Constant when both schedule lengths are zero.
    pub learning_rate: f64,
    /// Decoupled AdamW decay applied to all weights and biases.
    pub weight_decay: f64,
    /// Probability of masking a hidden activation during training only.
    #[serde(skip_serializing_if = "zero")]
    pub dropout: f64,
    /// Mix this fraction of a uniform distribution into classification labels.
    #[serde(skip_serializing_if = "zero")]
    pub label_smoothing: f64,
    /// Relative loss weights in class ID order, selected before smoothing.
    /// Multiplied by the row weights, if any. Validation is always unweighted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_weights: Option<Vec<f32>>,
    /// Ranking only. Use `ndcg_at_10` to emphasize swaps near the top.
    /// See [`crate::ranking::ranknet_pairs`] to inspect a query's weights.
    #[serde(skip_serializing_if = "zero")]
    pub rank_weighting: RankWeighting,
    /// Training-only CSV column of relative loss weights: zero or `[1e-6, 1e6]`.
    /// Each batch divides by its total combined weight. Zero-mass batches
    /// advance the input cursor without an optimizer update. All physical
    /// rows still contribute to preprocessing. Unsupported for ranking.
    ///
    /// ```
    /// let mut config = tabrivet::Config::load("examples/bells/plain.yaml".as_ref())?;
    /// config.training.weight_column = Some("share".into());
    /// let scan = tabrivet::data::inspect(&config)?;
    /// let weights = scan.row_weights.unwrap();
    /// assert_eq!((weights.positive_rows, weights.zero_rows), (2, 2));
    /// assert_eq!(weights.effective_rows, 1.6);
    /// assert_eq!(scan.profile.target.mean, 6.0); // all four training labels
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_column: Option<String>,
    /// Regression only: switch from squared error to Huber loss. The threshold
    /// is in fitted target-scale units (standard deviations by default).
    /// Validation still uses RMSE in the original units.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub huber_delta: Option<f64>,
    /// Alternative to `huber_delta`: limit the Huber slope at an absolute
    /// miss in original target units (for example, 2 mpg). The fitted
    /// training divisor converts this to a delta in [1e-6, 1e6].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub huber_cutoff: Option<f64>,
    /// Optional global gradient L2 norm cap, applied before AdamW.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_norm: Option<f64>,
    /// Updates to ramp linearly from zero to the peak rate.
    #[serde(skip_serializing_if = "zero")]
    pub warmup_steps: u64,
    /// Updates after the peak to reach the final rate, then hold it.
    #[serde(skip_serializing_if = "zero")]
    pub cosine_steps: u64,
    /// Cosine schedule floor. Defaults to 10% of the peak rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_learning_rate: Option<f64>,
    pub seed: u64,
    /// Epochs without improvement before stopping. Zero disables patience.
    pub patience: u32,
    /// Defaults to the task loss. Binary recipes may select by `roc_auc`.
    #[serde(skip_serializing_if = "zero")]
    pub selection_metric: SelectionMetric,
    /// Absolute margin for replacing the validation checkpoint. After the
    /// first epoch, [`crate::Metrics::score`] must be strictly below the
    /// selected score minus this margin, even with `patience = 0`. Defaults
    /// to zero. Use a finite, nonnegative value in the score's own units.
    /// Try other margins on recorded losses with [`Self::preview_stopping`].
    #[serde(skip_serializing_if = "zero")]
    pub min_delta: f64,
    /// Updates between periodic saves. Zero leaves epoch and pause saves enabled.
    pub checkpoint_steps: u64,
    /// Save every N completed epochs (1 by default). Validation and best
    /// selection still run every epoch. A pause, stop or step checkpoint
    /// commits pending improvements even between these boundaries.
    #[serde(skip_serializing_if = "every_epoch")]
    pub checkpoint_epochs: u32,
    pub device: Backend,
    /// CPU compute budget for this run (process-wide with the torch feature).
    pub threads: usize,
}

// Preserve v1 training headers and recipe identities at the original cadence.
fn every_epoch(interval: &u32) -> bool {
    *interval == 1
}

impl Default for Training {
    fn default() -> Self {
        Self {
            epochs: 30,
            batch_size: 64,
            shuffle_batches: 16,
            learning_rate: 0.003,
            weight_decay: 0.01,
            dropout: 0.,
            label_smoothing: 0.,
            class_weights: None,
            rank_weighting: RankWeighting::default(),
            weight_column: None,
            huber_delta: None,
            huber_cutoff: None,
            clip_norm: None,
            warmup_steps: 0,
            cosine_steps: 0,
            min_learning_rate: None,
            seed: 42,
            patience: 5,
            selection_metric: SelectionMetric::default(),
            min_delta: 0.,
            checkpoint_steps: 1000,
            checkpoint_epochs: 1,
            device: Backend::Cpu,
            threads: 1,
        }
    }
}

impl Training {
    pub(crate) fn validate_huber(&self, task: Task) -> Result<()> {
        ensure!(
            self.huber_delta.is_none() || self.huber_cutoff.is_none(),
            "choose either huber_delta (scaled) or huber_cutoff (target units)"
        );
        if let Some(delta) = self.huber_delta {
            ensure!(
                task == Task::Regression && (1e-6..=1e6).contains(&delta),
                "huber_delta requires regression and a threshold in [1e-6, 1e6]"
            );
        }
        if let Some(cutoff) = self.huber_cutoff {
            ensure!(
                task == Task::Regression && cutoff.is_finite() && cutoff > 0.,
                "huber_cutoff requires regression and a finite positive threshold in target units"
            );
        }
        Ok(())
    }

    /// Rate for the next optimizer update, given the number already committed.
    /// A longer epoch limit on resume does not stretch the schedule.
    pub fn next_learning_rate(&self, completed: u64) -> f64 {
        let peak = self.warmup_steps.saturating_sub(1);
        if completed < peak {
            return self.learning_rate * ((completed + 1) as f64 / self.warmup_steps as f64);
        }
        if self.cosine_steps == 0 || completed == peak {
            return self.learning_rate;
        }
        let floor = self.min_learning_rate.unwrap_or(0.1 * self.learning_rate);
        let elapsed = completed - peak;
        if elapsed >= self.cosine_steps {
            return floor;
        }
        let t = elapsed as f64 / self.cosine_steps as f64;
        floor + (self.learning_rate - floor) * (1. + (std::f64::consts::PI * t).cos()) * 0.5
    }

    pub fn validate(&self, schema: &Schema, model: Model) -> Result<()> {
        model.validate(schema)?;
        self.validate_stopping()?;
        ensure!(
            self.selection_metric != SelectionMetric::RocAuc || schema.task == Task::Binary,
            "roc_auc selection requires binary classification"
        );
        ensure!(
            (1..=1_000_000).contains(&self.checkpoint_epochs),
            "checkpoint_epochs must be 1..1000000"
        );
        model.validate_activations(schema, self.batch_size)?;
        ensure!(
            self.batch_bytes(2 * schema.features.len()) <= MAX_BATCH_BYTES,
            "batch inputs exceed 64 MiB, reduce batch_size"
        );
        ensure!(
            (1..=1024).contains(&self.shuffle_batches),
            "shuffle_batches must be 1..1024"
        );
        ensure!((1..=256).contains(&self.threads), "threads must be 1..256");
        ensure!(
            self.learning_rate > 0. && self.learning_rate <= 1.,
            "learning_rate must be in (0, 1]"
        );
        ensure!(
            (0.0..=1.0).contains(&self.weight_decay),
            "weight_decay must be in [0, 1]"
        );
        ensure!(
            (0.0..=0.9).contains(&self.dropout),
            "dropout must be in [0, 0.9]"
        );
        ensure!(
            (0.0..1.0).contains(&self.label_smoothing)
                && (self.label_smoothing == 0. || schema.task.is_classification()),
            "label_smoothing must be in [0, 1) and requires a classifier"
        );
        if let Some(weights) = &self.class_weights {
            ensure!(
                schema.task.is_classification()
                    && weights.len() == schema.classes.unwrap_or(2)
                    && weights.iter().all(|w| (1e-6..=1e6).contains(w)),
                "class_weights requires a classifier and one weight in [1e-6, 1e6] per class ID"
            );
        }
        ensure!(
            self.rank_weighting == RankWeighting::Uniform || schema.task == Task::Ranking,
            "rank_weighting requires ranking"
        );
        if let Some(name) = &self.weight_column {
            schema.validate_weight_column(name)?;
        }
        self.validate_huber(schema.task)?;
        ensure!(
            schema.target_transform == TargetTransform::Identity
                || (self.huber_cutoff.is_none() && self.huber_delta.is_none()),
            "log1p regression requires squared loss; Huber thresholds have different units"
        );
        ensure!(
            self.clip_norm.is_none_or(|v| v.is_finite() && v > 0.),
            "clip_norm must be finite and positive"
        );
        ensure!(
            self.min_learning_rate
                .is_none_or(|v| self.cosine_steps > 0 && v > 0. && v <= self.learning_rate),
            "min_learning_rate requires cosine_steps and a rate in (0, learning_rate]"
        );
        ensure!(
            self.next_learning_rate(0) as f32 > 0. && self.next_learning_rate(u64::MAX) as f32 > 0.,
            "learning rate underflows float32"
        );
        let limit = self.max_shuffle_batches(schema);
        ensure!(
            limit > 0,
            "shuffle buffer exceeds 64 MiB, reduce batch_size"
        );
        ensure!(
            self.shuffle_batches <= limit,
            "shuffle buffer exceeds 64 MiB, reduce batch_size or set shuffle_batches to at most {limit}"
        );
        Ok(())
    }

    pub(crate) fn batch_bytes(&self, inputs: usize) -> usize {
        4 * self.batch_size * (inputs + 1 + usize::from(self.weight_column.is_some()))
    }

    // Called with validated column counts and batch size. The packed shape
    // is independent of the number of levels the training scan will find.
    pub(crate) fn shuffle_batch_bytes(&self, schema: &Schema) -> usize {
        let row = 4 * schema.features.len()
            + 2 * schema.categorical.len()
            + 4
            + 4 * usize::from(self.weight_column.is_some());
        if schema.group.is_some() {
            // One pair of u32 endpoints per query, no per-row permutation.
            self.batch_size * row + 8
        } else {
            self.batch_size * (row + 4)
        }
    }

    pub(crate) fn max_shuffle_batches(&self, schema: &Schema) -> usize {
        (MAX_BATCH_BYTES / self.shuffle_batch_bytes(schema)).min(1024)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub version: u32,
    pub data: Data,
    pub schema: Schema,
    #[serde(default)]
    pub model: Model,
    #[serde(default)]
    pub training: Training,
}

impl Config {
    /// Build an experiment in Rust using the same defaults as a minimal YAML file.
    pub fn new(schema: Schema, train: impl Into<PathBuf>, validation: impl Into<PathBuf>) -> Self {
        Self {
            version: FORMAT,
            schema,
            data: Data {
                train: train.into(),
                validation: validation.into(),
            },
            model: Model::default(),
            training: Training::default(),
        }
    }

    /// Save an editable template without overwriting any existing file.
    pub fn write_new(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        self.validate()?;
        let content = if yaml(path) {
            serde_saphyr::to_string(self)?
        } else {
            toml::to_string_pretty(self)?
        };
        crate::storage::atomic(path, false, |f| Ok(f.write_all(content.as_bytes())?))
    }

    /// Read a versioned file, reject invalid budgets and resolve data paths.
    /// Ordinary relative paths start beside the recipe. A leading `@data/`
    /// selects the external root described by [`dataset_path`].
    /// To check the contents of the CSV files use [`crate::data::inspect`].
    /// For a recipe with only `data.train`, use
    /// [`crate::data::CsvTimeFolds::from_recipe`], [`crate::data::CsvFolds::from_recipe`]
    /// or [`crate::data::VocabularyReport::from_recipe`].
    pub fn load(path: &Path) -> Result<Self> {
        let (mut config, base) = read_recipe::<Self>(path)?;
        config.validate()?;
        config.data.resolve(&base)?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.version == FORMAT,
            "unsupported config version {}, expected {FORMAT}",
            self.version
        );
        ensure!(
            self.data.train != self.data.validation,
            "training and validation require different files"
        );
        self.training.validate(&self.schema, self.model)
    }
}

/// Resolve relative inputs beside the actual recipe, including when the
/// caller opened it via a symlink. Each workflow selects the CSVs it needs.
pub(crate) fn read_recipe<T: serde::de::DeserializeOwned>(path: &Path) -> Result<(T, PathBuf)> {
    let mut path = dataset_path(path)?
        .canonicalize()
        .with_context(|| format!("cannot open config {}", path.display()))?;
    let recipe = read_settings(&path)?;
    ensure!(path.pop(), "expected a config file");
    Ok((recipe, path))
}

pub(crate) fn resolve_csv(base: &Path, input: &Path) -> Result<PathBuf> {
    let path = base
        .join(dataset_path(input)?)
        .canonicalize()
        .with_context(|| format!("cannot locate {}", input.display()))?;
    ensure!(path.is_file(), "{} must be a regular file", path.display());
    Ok(path)
}

pub(crate) fn read_settings<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    const LIMIT: u64 = 1024 * 1024;
    let stat = fs::metadata(path)?;
    ensure!(stat.is_file(), "expected a regular config file");
    ensure!(stat.len() <= LIMIT, "config exceeds 1 MiB");
    let mut content = String::new();
    fs::File::open(path)?
        .take(LIMIT + 1)
        .read_to_string(&mut content)?;
    ensure!(content.len() as u64 <= LIMIT, "config exceeds 1 MiB");
    if yaml(path) {
        serde_saphyr::from_str(&content)
            .with_context(|| format!("invalid YAML in {}", path.display()))
    } else {
        toml::from_str(&content).with_context(|| format!("invalid TOML in {}", path.display()))
    }
}

fn yaml(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
version = 1
[data]
train = "a.csv"
validation = "b.csv"
[schema]
task = "binary"
target = "y"
features = ["x"]
"#;

    #[test]
    fn rejects_unknown_keys_and_leakage() {
        assert!(toml::from_str::<Config>(&format!("{SAMPLE}targte = 'bad'")).is_err());
        let mut config: Config = toml::from_str(SAMPLE).unwrap();
        assert!(config.validate().is_ok());
        config.schema.features.push("y".into());
        assert!(config.validate().is_err());
    }

    #[test]
    fn hash_buckets_require_unique_categorical_names_and_a_shared_budget() -> Result<()> {
        let mut schema = Schema::new(Task::Binary, "y", vec!["price".into()]);
        schema.categorical = vec!["sku".into(), "store".into()];
        schema.hash_buckets.insert("sku".into(), 4095);
        schema.hash_buckets.insert("store".into(), 1);
        schema.validate()?;
        for (name, n) in [
            ("sku", 4096),
            ("sku", usize::MAX),
            ("store", 0),
            ("price", 1),
            ("y", 1),
            ("unknown", 1),
        ] {
            let mut invalid = schema.clone();
            if name != "sku" {
                invalid.hash_buckets.remove("sku");
            }
            invalid.hash_buckets.insert(name.into(), n);
            assert!(invalid.validate().is_err(), "{name}={n}");
        }
        let duplicate = r#"{"task":"binary","target":"y","categorical":["sku"],"hash_buckets":{"sku":3,"sku":4}}"#;
        assert!(serde_json::from_str::<Schema>(duplicate).is_err());
        assert!(serde_saphyr::from_str::<Schema>(duplicate).is_err());
        Ok(())
    }

    #[test]
    fn numeric_intervals_have_separate_column_and_width_limits() -> Result<()> {
        let mut s = Schema::new(
            Task::Binary,
            "y",
            (0..33).map(|i| format!("x{i}")).collect(),
        );
        s.categorical.push("c".into());
        s.hash_buckets.insert("c".into(), MAX_HASH_BUCKETS);
        s.piecewise_bins = (0..32).map(|i| (format!("x{i}"), 32)).collect();
        s.validate()?;
        for (name, count) in [("x0", 33), ("x0", usize::MAX), ("x0", 1), ("x0", 0)] {
            let mut bad = s.clone();
            bad.piecewise_bins.insert(name.into(), count);
            assert!(bad.validate().is_err());
        }
        s.piecewise_bins.values_mut().for_each(|n| *n = 2);
        s.piecewise_bins.insert("x32".into(), 2);
        assert!(s.validate().is_err());
        for (name, count) in [("x0", 65), ("c", 3), ("y", 3), ("unknown", 3)] {
            s.piecewise_bins = [(name.to_owned(), count)].into();
            assert!(s.validate().is_err());
        }
        let duplicate =
            r#"{"task":"binary","target":"y","features":["x"],"piecewise_bins":{"x":2,"x":3}}"#;
        assert!(serde_json::from_str::<Schema>(duplicate).is_err());
        assert!(serde_saphyr::from_str::<Schema>(duplicate).is_err());
        Ok(())
    }

    #[test]
    fn rejects_invalid_training_budgets() {
        let mut config: Config = toml::from_str(SAMPLE).unwrap();
        config.training.batch_size = usize::MAX;
        assert!(config.validate().is_err());
        config.training = Training {
            learning_rate: f64::NAN,
            ..Training::default()
        };
        assert!(config.validate().is_err());
        config.training = Training {
            batch_size: 65536,
            shuffle_batches: 1024,
            ..Training::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn rate_reaches_peak_and_holds_floor_across_epoch_extensions() {
        let mut settings = Training {
            learning_rate: 0.01,
            warmup_steps: 4,
            cosine_steps: 10,
            min_learning_rate: Some(0.002),
            ..Training::default()
        };
        for (completed, expected) in [
            (0, 0.0025),
            (3, 0.01),
            (8, 0.006),
            (13, 0.002),
            (u64::MAX, 0.002),
        ] {
            assert!((settings.next_learning_rate(completed) - expected).abs() < 1e-12);
        }
        settings.warmup_steps = 0;
        assert_eq!(settings.next_learning_rate(0), 0.01);
        assert_eq!(settings.next_learning_rate(10), 0.002);
    }

    #[test]
    fn rejects_invalid_regularization_and_schedule() -> Result<()> {
        let mut cfg: Config = toml::from_str(SAMPLE)?;
        for field in [
            "dropout = -0.01",
            "dropout = 1.0",
            "label_smoothing = 1.0",
            "class_weights = []",
            "class_weights = [1.0, 0.0]",
            "class_weights = [1.0, 2.0, 3.0]",
            "class_weights = [nan, 1.0]",
            "clip_norm = 0.0",
            "clip_norm = inf",
            "min_learning_rate = 0.001",
            "cosine_steps = 10\nmin_learning_rate = 0.1",
        ] {
            let invalid: Config = toml::from_str(&format!("{SAMPLE}\n[training]\n{field}"))?;
            assert!(invalid.validate().is_err(), "{field}");
        }
        cfg.training.class_weights = Some(vec![1., 4.]);
        cfg.validate()?;
        cfg.schema.task = Task::Regression;
        assert!(cfg.validate().is_err());
        cfg.training.class_weights = None;
        cfg.training.label_smoothing = 0.1;
        assert!(cfg.validate().is_err());
        Ok(())
    }

    #[test]
    fn robust_scaling_is_opt_in_and_only_for_point_regression() -> Result<()> {
        let mut cfg: Config = toml::from_str(SAMPLE)?;
        assert_eq!(cfg.schema.target_scaling, TargetScaling::Standard);
        assert!(!serde_json::to_string(&cfg)?.contains("target_scaling"));
        cfg.schema.target_scaling = TargetScaling::Robust;
        for task in [
            Task::Binary,
            Task::Multiclass,
            Task::Poisson,
            Task::Ranking,
            Task::Quantile,
        ] {
            cfg.schema.task = task;
            assert!(
                cfg.validate()
                    .unwrap_err()
                    .to_string()
                    .contains("target_scaling")
            );
        }
        cfg.schema.task = Task::Regression;
        cfg.validate()?;
        let text = toml::to_string(&cfg)?;
        assert!(text.contains("target_scaling = \"robust\""));
        assert_eq!(toml::from_str::<Config>(&text)?.schema, cfg.schema);
        Ok(())
    }

    #[test]
    fn huber_only_applies_to_point_regression_and_preserves_default_recipes() -> Result<()> {
        let mut cfg: Config = toml::from_str(SAMPLE)?;
        assert!(!serde_json::to_string(&cfg)?.contains("huber_"));
        cfg.training.huber_cutoff = Some(2.);
        assert!(cfg.validate().is_err());
        cfg.training.huber_cutoff = None;
        cfg.training.huber_delta = Some(0.5);
        assert!(cfg.validate().is_err());
        cfg.schema.task = Task::Quantile;
        cfg.schema.quantile = Some(0.5);
        assert!(cfg.validate().is_err());
        cfg.schema.task = Task::Regression;
        cfg.schema.quantile = None;
        cfg.validate()?;
        cfg.training.huber_cutoff = Some(2.);
        assert!(cfg.validate().unwrap_err().to_string().contains("either"));
        cfg.training.huber_delta = None;
        cfg.validate()?;
        for cutoff in [f64::NAN, f64::INFINITY, -1., 0.] {
            cfg.training.huber_cutoff = Some(cutoff);
            assert!(cfg.validate().is_err());
        }
        cfg.training.huber_cutoff = None;
        for delta in [f64::NAN, f64::INFINITY, -1., 0., 1e-7, 1e7] {
            cfg.training.huber_delta = Some(delta);
            assert!(cfg.validate().is_err());
        }
        Ok(())
    }

    #[test]
    fn bounds_scoring_batches_for_wide_inputs_and_deep_models() -> Result<()> {
        let mut config: Config = toml::from_str(SAMPLE)?;
        config.schema.features = (0..MAX_FEATURES).map(|n| format!("f{n}")).collect();
        let schema = &config.schema;
        let small = Model::default();
        small.validate(schema)?;
        small.validate_batch(schema, 4096)?;
        for size in [0, 8192, usize::MAX] {
            assert!(small.validate_batch(schema, size).is_err());
        }
        let deep = Model {
            width: 256,
            blocks: 8,
            ..Model::default()
        };
        deep.validate(schema)?;
        deep.validate_batch(schema, 4096)?;
        assert!(deep.validate_batch(schema, 8000).is_err());
        // Scoring saved vectors does not revisit the eight hidden blocks.
        let last = MAX_BATCH_BYTES / (4 * (deep.width + schema.outputs()));
        deep.validate_head(schema, last)?;
        assert!(deep.validate_head(schema, last + 1).is_err());
        assert!(small.validate_head(schema, 65_537).is_err());
        Ok(())
    }
}
