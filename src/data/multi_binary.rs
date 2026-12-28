//! Independent binary outputs on one shared network. The ordinary binary
//! schema names the primary outcome. `targets` fixes the output order.
//! Mask and target columns are never input channels.
use super::{Batch, Dataset, Decoder, Profile, Rows};
use crate::{
    ClassificationScores, Metrics, SelectionMetric, Task,
    config::{self, Schema},
    model::row::RowNetwork,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, path::Path};

mod bundle;
mod decoded;
pub use decoded::{DecodedRmse, DecodedScore};
#[cfg(all(feature = "train", not(feature = "torch")))]
mod fit;
#[cfg(all(feature = "train", not(feature = "torch")))]
pub use fit::{
    Report,
    monitor::{DecodedSelection, Rejection},
    recovery::{RunOptions, RunReport, train_run},
    train,
};
#[cfg(all(feature = "train", not(feature = "torch")))]
mod loss;
#[cfg(all(feature = "train", not(feature = "torch")))]
pub(crate) use loss::Cells;

/// An observed response must be 0 or 1. If supplied, the mask is a separate
/// 0/1 column; a zero skips the corresponding field before parsing it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub name: String,
    pub mask: Option<String>,
    #[serde(default = "unit")]
    pub weight: f32,
}

fn unit() -> f32 {
    1.
}

/// Explicit opt-in recipe. All heads share the same two source files.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub version: u32,
    pub data: config::Data,
    pub schema: Schema,
    pub targets: Vec<Target>,
    #[serde(default)]
    pub model: config::Model,
    #[serde(default)]
    pub training: config::Training,
}

fn validate_targets(schema: &Schema, targets: &[Target], weight: Option<&str>) -> Result<usize> {
    ensure!(
        schema.task == Task::Binary,
        "multiple outputs require a binary schema"
    );
    ensure!(
        (1..=16).contains(&targets.len()),
        "expected 1..16 binary targets"
    );
    let mut names: BTreeSet<&str> = schema
        .features
        .iter()
        .chain(&schema.categorical)
        .map(String::as_str)
        .chain(weight)
        .collect();
    for target in targets {
        ensure!(
            target.weight.is_finite() && target.weight >= 0.,
            "invalid weight for {}",
            target.name
        );
        for name in std::iter::once(&target.name).chain(&target.mask) {
            Schema::validate_name(name)?;
            ensure!(
                names.insert(name),
                "duplicate or overlapping target, mask, weight or feature: {name}"
            );
        }
    }
    let primary = targets
        .iter()
        .position(|t| t.name == schema.target)
        .context("primary schema.target is missing from targets")?;
    ensure!(
        targets[primary].weight > 0.,
        "primary target needs positive objective weight"
    );
    Ok(primary)
}

impl Recipe {
    pub fn load(path: &Path) -> Result<Self> {
        let (mut recipe, base) = config::read_recipe::<Self>(path)?;
        recipe.validate()?;
        recipe.data.resolve(&base)?;
        Ok(recipe)
    }

    pub fn validate(&self) -> Result<()> {
        self.primary().map(|_| ())
    }

    fn primary(&self) -> Result<usize> {
        ensure!(
            self.version == config::FORMAT,
            "unsupported multi-binary recipe version"
        );
        ensure!(
            self.data.train != self.data.validation,
            "use separate training and validation CSVs"
        );
        self.training.validate(&self.schema, self.model)?;
        ensure!(
            self.model.shared_members == 1 && self.training.device == crate::Backend::Cpu,
            "multi-binary requires a single shared trunk on native CPU"
        );
        ensure!(
            self.training.class_weights.is_none() && self.training.label_smoothing == 0.,
            "use target weights without class weights or label smoothing"
        );
        let primary = validate_targets(
            &self.schema,
            &self.targets,
            self.training.weight_column.as_deref(),
        )?;
        let label_bytes = self.training.batch_size * self.targets.len() * size_of::<Option<bool>>();
        ensure!(
            self.training.shuffle_batch_bytes(&self.schema) + label_bytes
                <= config::MAX_BATCH_BYTES / self.training.shuffle_batches,
            "multi-binary shuffle buffer exceeds 64 MiB, reduce shuffle_batches or batch_size"
        );
        Ok(primary)
    }
}

struct Labels {
    columns: Vec<(usize, Option<usize>)>,
    reference: Option<usize>,
}

impl Labels {
    fn open<'a>(
        path: &Path,
        schema: &'a Schema,
        targets: &[Target],
        weight: Option<&'a str>,
        decoded: Option<&DecodedRmse>,
    ) -> Result<(Rows<'a>, Self)> {
        let (reader, header) = Decoder::open_strict(path, true)?;
        let index = |name: &str| {
            header
                .get(name)
                .copied()
                .with_context(|| format!("missing CSV column {name}"))
        };
        let columns = targets
            .iter()
            .map(|t| Ok((index(&t.name)?, t.mask.as_deref().map(index).transpose()?)))
            .collect::<Result<_>>()?;
        let reference = decoded.map(|m| index(&m.reference)).transpose()?;
        // The scalar decoder must not inspect even the primary label: it may
        // contain an arbitrary sentinel on an auxiliary-only row.
        let rows = Rows::from_csv((reader, header), schema, false, None, weight)?;
        Ok((rows, Self { columns, reference }))
    }

    fn reference(&self, row: &super::Record<'_>) -> Result<Option<f64>> {
        let Some(col) = self.reference else {
            return Ok(None);
        };
        let field = row.fields.field(col);
        if super::categories::missing(field) {
            return Ok(None);
        }
        let value = field
            .parse::<f64>()
            .context("invalid decoded RMSE reference")?;
        ensure!(value.is_finite(), "non-finite decoded RMSE reference");
        Ok(Some(value))
    }

    fn append(&self, row: &super::Record<'_>, values: &mut Vec<Option<bool>>) -> Result<()> {
        let binary = |col| match row.fields.field(col) {
            "0" => Ok(false),
            "1" => Ok(true),
            _ => anyhow::bail!(
                "expected 0 or 1 in observed binary label or mask column {}",
                col + 1
            ),
        };
        for &(label, mask) in &self.columns {
            let observed = mask.map(binary).transpose()?.unwrap_or(true);
            values.push(if observed { Some(binary(label)?) } else { None });
        }
        Ok(())
    }
}

fn validate_profile(profile: &Profile, outputs: usize) -> Result<()> {
    profile.validate()?;
    ensure!(
        profile.model.shared_members == 1,
        "expected one shared trunk"
    );
    ensure!(
        profile.parameter_count() + (outputs - 1) * (profile.model.width + 1)
            <= config::MAX_PARAMETERS,
        "multi-binary parameter limit exceeded"
    );
    Ok(())
}

fn validate_batch(profile: &Profile, outputs: usize, size: usize, decoded: bool) -> Result<()> {
    profile.validate_batch(size)?;
    ensure!(
        size * (profile.model.width * (profile.model.blocks + 1) + outputs)
            <= config::MAX_BATCH_BYTES / 4,
        "multi-binary activation limit exceeded"
    );
    ensure!(
        size * (4 * (profile.inputs() + 1)
            + outputs * size_of::<Option<bool>>()
            + usize::from(decoded) * size_of::<Option<f64>>())
            <= config::MAX_BATCH_BYTES,
        "multi-binary scoring batch exceeds 64 MiB, reduce batch_size"
    );
    Ok(())
}

/// Unweighted held-out metrics in output order. A head with no observed
/// responses has zero support and no metrics. A single class has no AUC.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Scores {
    pub name: String,
    pub observed: u64,
    pub positive: u64,
    pub metrics: Option<Metrics>,
    pub roc_auc: Option<f64>,
}

fn score_names(targets: &[Target]) -> impl Iterator<Item = String> {
    targets.iter().map(|t| format!("p_{}", t.name))
}

// Keep the probability rounding identical during selection and CSV export.
fn probability(z: f32) -> f64 {
    let mut positive = 0.;
    let (_, _, sum) = crate::metrics::class_stats(&[z], 1., |w| positive = w);
    positive / sum
}

/// Recomputed decoded RMSE and the individual binary scores on one split.
#[derive(Debug, PartialEq, Serialize)]
pub struct DecodedEvaluation {
    pub decoded_rmse: DecodedScore,
    pub validation: Vec<Scores>,
}

struct Validation {
    heads: Vec<Scores>,
    decoded: Option<DecodedScore>,
}

fn score(
    net: &RowNetwork,
    profile: &Profile,
    targets: &[Target],
    path: &Path,
    size: usize,
    decoded: Option<&DecodedRmse>,
) -> Result<(Validation, Dataset)> {
    validate_batch(profile, targets.len(), size, decoded.is_some())?;
    let (mut rows, labels) = Labels::open(path, &profile.schema, targets, None, decoded)?;
    let mut monitor = decoded
        .map(|m| decoded::Accumulator::new(m, targets))
        .transpose()?;
    let mut references = Vec::with_capacity(if decoded.is_some() { size } else { 0 });
    let mut probabilities = Vec::with_capacity(targets.len());
    let mut accumulators = targets
        .iter()
        .map(|_| Ok((ClassificationScores::new(2)?, 0u64, 0u64)))
        .collect::<Result<Vec<_>>>()?;
    let mut batch = Batch::default();
    let mut values = Vec::new();
    loop {
        batch.clear();
        values.clear();
        references.clear();
        while batch.y.len() < size {
            let Some(row) = rows.next()? else { break };
            labels.append(&row, &mut values)?;
            if monitor.is_some() {
                references.push(labels.reference(&row)?);
            }
            batch.append_record(profile, &row)?;
        }
        if batch.y.is_empty() {
            break;
        }
        let logits = net.score(&batch.x, batch.y.len())?;
        if let Some(monitor) = &mut monitor {
            for (row, &reference) in logits.chunks_exact(targets.len()).zip(&references) {
                probabilities.clear();
                probabilities.extend(row.iter().copied().map(probability));
                monitor.push(reference, &probabilities)?;
            }
        }
        for (i, (label, z)) in values.iter().zip(logits).enumerate() {
            if let Some(y) = label {
                let (scores, observed, positive) = &mut accumulators[i % targets.len()];
                scores.push_logits(usize::from(*y), &[z])?;
                *observed += 1;
                *positive += u64::from(*y);
            }
        }
    }
    ensure!(rows.count > 0, "empty evaluation split");
    let metrics = targets
        .iter()
        .zip(accumulators)
        .map(|(t, (scores, observed, positive))| {
            let report = (observed > 0).then(|| scores.finish()).transpose()?;
            Ok(Scores {
                name: t.name.clone(),
                observed,
                positive,
                roc_auc: report.as_ref().and_then(|r| r.roc_auc),
                metrics: report.map(|r| r.metrics),
            })
        })
        .collect::<Result<_>>()?;
    Ok((
        Validation {
            heads: metrics,
            decoded: monitor.map(decoded::Accumulator::finish).transpose()?,
        },
        rows.dataset()?,
    ))
}

/// A selected multi-output checkpoint. Load without access to training data.
pub struct Predictor {
    profile: Profile,
    targets: Vec<Target>,
    network: RowNetwork,
    epoch: u32,
    selection: SelectionMetric,
    decoded: Option<DecodedRmse>,
}

impl Predictor {
    /// Feature transforms and primary schema. See `targets` for the full
    /// output layout, including additional parameters in the last layer.
    pub fn profile(&self) -> &Profile {
        &self.profile
    }
    pub fn parameter_count(&self) -> usize {
        self.profile.parameter_count() + (self.targets.len() - 1) * (self.profile.model.width + 1)
    }
    pub fn targets(&self) -> &[Target] {
        &self.targets
    }
    pub fn best_epoch(&self) -> u32 {
        self.epoch
    }
    /// Primary recipe setting. When [`Self::decoded_rmse`] is present,
    /// its RMSE determined the selected epoch.
    pub fn selection_metric(&self) -> SelectionMetric {
        self.selection
    }

    pub fn decoded_rmse(&self) -> Option<&DecodedRmse> {
        self.decoded.as_ref()
    }

    /// Score the saved scale against a numeric reference and the masked heads.
    /// Use [`Self::predict_csv`] for queries without labels or references.
    pub fn evaluate_decoded(&self, path: &Path, batch_size: usize) -> Result<DecodedEvaluation> {
        let spec = self
            .decoded_rmse()
            .context("model has no decoded RMSE monitor")?;
        let (result, _) = score(
            &self.network,
            &self.profile,
            &self.targets,
            path,
            batch_size,
            Some(spec),
        )?;
        Ok(DecodedEvaluation {
            validation: result.heads,
            decoded_rmse: result.decoded.context("missing decoded score")?,
        })
    }

    pub fn evaluate(&self, path: &Path, batch_size: usize) -> Result<Vec<Scores>> {
        Ok(score(
            &self.network,
            &self.profile,
            &self.targets,
            path,
            batch_size,
            None,
        )?
        .0
        .heads)
    }

    /// Stream class-1 probabilities in declared target order. Input rows need
    /// features only. Independent sigmoid outputs need not increase with time.
    pub fn predict_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        validate_batch(&self.profile, self.targets.len(), batch_size, false)?;
        crate::storage::atomic(output, false, |file| {
            let mut writer = csv::Writer::from_writer(file);
            writer.write_record(score_names(&self.targets))?;
            let count = super::batches(input, &self.profile, false, batch_size, |batch| {
                let logits = self.network.score(&batch.x, batch.y.len())?;
                for row in logits.chunks_exact(self.targets.len()) {
                    writer.write_record(row.iter().map(|&z| probability(z).to_string()))?;
                }
                Ok(())
            })?;
            writer.flush()?;
            Ok(count)
        })
    }
}
