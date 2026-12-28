//! One checksummed generation: counters, shuffle position, current parameters,
//! both AdamW moments and (after validation) the selected parameters.
use super::*;
use crate::{artifact, model};
use safetensors::{Dtype, SafeTensors};
use sha2::Digest;

const KEY: &str = "tabrivet_multi_binary_run";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Progress {
    signature: String,
    cursor: Cursor,
    completed_epochs: u32,
    steps: u64,
    skipped: u64,
    best: Option<(u32, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decoded_rmse: Option<DecodedRmse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last: Option<DecodedScore>,
}

impl Progress {
    fn validate(
        &self,
        settings: &config::Training,
        identity: &Identity,
    ) -> Result<StoppingPreview> {
        ensure!(
            self.signature == identity.signature,
            "different multi-binary run"
        );
        let done = self.completed_epochs;
        ensure!(
            self.decoded_rmse == identity.decoded_rmse
                && self.last.is_some() == (done > 0 && self.decoded_rmse.is_some()),
            "inconsistent decoded RMSE monitor or validation state"
        );
        let size = settings.batch_size as u64;
        let block = size * settings.shuffle_batches as u64;
        let rows = identity.inputs.train.rows;
        let c = self.cursor;
        ensure!(
            done <= settings.epochs
                && c.block_start < rows
                && c.block_start.is_multiple_of(block)
                && (c.consumed as u64) < block.min(rows - c.block_start)
                && c.consumed.is_multiple_of(settings.batch_size)
                && (c.offset == 0) == (c.rows() == 0),
            "invalid multi-binary cursor"
        );
        let batches = rows.div_ceil(size) * u64::from(done) + c.rows() / size;
        ensure!(
            self.steps >= u64::from(done) && self.steps.checked_add(self.skipped) == Some(batches),
            "multi-binary batch counters disagree"
        );
        let Some((epoch, loss)) = self.best else {
            ensure!(done == 0, "missing selected model");
            return Ok(StoppingPreview::EMPTY);
        };
        ensure!(
            (1..=done).contains(&epoch) && loss.is_finite() && loss >= 0.,
            "invalid selected checkpoint"
        );
        if let Some(last) = self.last {
            ensure!(
                last.observed > 0
                    && last.observed.checked_add(last.missing)
                        == Some(identity.inputs.validation.rows)
                    && last.rmse.is_finite()
                    && last.rmse >= 0.
                    && if epoch == done {
                        last.rmse == loss
                    } else {
                        !settings.stopping_rule().improves(last.rmse, loss)
                    },
                "invalid decoded RMSE coverage or last score"
            );
        }
        let stale = done - epoch;
        let early_stopped = settings.stopping_rule().exhausted(stale);
        ensure!(
            (!early_stopped || stale == settings.patience)
                && (c.rows() == 0 || (!early_stopped && done < settings.epochs)),
            "checkpoint past stopping point"
        );
        Ok(StoppingPreview {
            best_epoch: epoch,
            best_score: loss,
            completed_epochs: done,
            early_stopped,
        })
    }
}

pub(super) fn save(path: &Path, state: &Run<'_>, identity: &Identity) -> Result<()> {
    let progress = Progress {
        signature: identity.signature.clone(),
        cursor: state.cursor,
        completed_epochs: state.stopping.completed_epochs,
        steps: state.steps,
        skipped: state.skipped,
        decoded_rmse: state.decoded.cloned(),
        last: state.last,
        best: state
            .best
            .as_ref()
            .map(|_| (state.stopping.best_epoch, state.stopping.best_score)),
    };
    progress.validate(&state.recipe.training, identity)?;
    let metadata = serde_json::to_string(&progress)?;
    let mut hash = artifact::digest_start(&metadata);
    let layout = model::output_shapes(state.profile, state.recipe.targets.len());
    let mut tensors = Vec::new();
    for (prefix, weights) in [
        ("net", Some(&state.net.weights)),
        ("adam.first", Some(&state.optimizer.first)),
        ("adam.second", Some(&state.optimizer.second)),
        ("best", state.best.as_ref().map(|(w, _)| w)),
    ] {
        let Some(weights) = weights else { continue };
        ensure!(weights.len() == layout.len(), "incomplete tensor group");
        for ((key, shape), values) in layout.iter().zip(weights) {
            let name = format!("{prefix}.{key}");
            let raw: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            artifact::digest_tensor(&mut hash, &name, &raw)?;
            tensors.push((name, shape.iter().map(|&d| d as usize).collect(), raw));
        }
    }
    let bytes = artifact::encode_tensors(KEY, metadata, &hex::encode(hash.finalize()), &tensors)?;
    storage::atomic(path, true, |file| Ok(file.write_all(&bytes)?))
}

pub(super) struct Saved {
    weights: Vec<Tensor>,
    optimizer: AdamW,
    best: Option<Vec<Tensor>>,
    progress: Progress,
    stopping: StoppingPreview,
}

pub(super) fn load(
    path: &Path,
    recipe: &Recipe,
    profile: &Profile,
    identity: &Identity,
) -> Result<Saved> {
    let bytes = artifact::read_bounded(path, artifact::MAX_BYTES, artifact::MAX_HEADER)?;
    let (_, metadata) = SafeTensors::read_metadata(&bytes)?;
    let info = metadata
        .metadata()
        .as_ref()
        .context("missing run metadata")?;
    let raw = info
        .get(KEY)
        .context("expected a multi-binary recovery checkpoint")?;
    let progress: Progress = serde_json::from_str(raw)?;
    let settings = &recipe.training;
    let stopping = progress.validate(settings, identity)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let layout = model::output_shapes(profile, recipe.targets.len());
    ensure!(
        tensors.len() == layout.len() * (3 + usize::from(progress.best.is_some())),
        "incorrect recovery tensor count"
    );
    let mut hash = artifact::digest_start(raw);
    let mut group = |prefix: &str| -> Result<Vec<Tensor>> {
        let mut weights = Vec::with_capacity(layout.len());
        for (key, shape) in &layout {
            let name = format!("{prefix}.{key}");
            let tensor = tensors.tensor(&name)?;
            ensure!(
                tensor.dtype() == Dtype::F32
                    && tensor
                        .shape()
                        .iter()
                        .copied()
                        .eq(shape.iter().map(|&d| d as usize)),
                "invalid tensor {name}"
            );
            artifact::digest_tensor(&mut hash, &name, tensor.data())?;
            weights.push(
                tensor
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f32::from_le_bytes(*v))
                    .collect(),
            );
        }
        Ok(weights)
    };
    let weights = group("net")?;
    let optimizer = AdamW {
        first: group("adam.first")?,
        second: group("adam.second")?,
    };
    let best = progress.best.map(|_| group("best")).transpose()?;
    ensure!(
        info.get("sha256") == Some(&hex::encode(hash.finalize())),
        "recovery checksum mismatch"
    );
    Ok(Saved {
        weights,
        optimizer,
        best,
        progress,
        stopping,
    })
}

impl Saved {
    // Only checkpoint decoding can trigger fallback. Failure to open the
    // validation data or allocate a worker pool must leave both files intact.
    pub(super) fn restore<'a>(
        self,
        recipe: &'a Recipe,
        profile: &'a Profile,
        identity: &'a Identity,
    ) -> Result<Run<'a>> {
        let Self {
            weights,
            optimizer,
            best,
            progress,
            stopping,
        } = self;
        let settings = &recipe.training;
        // Recover support and losses from the selected parameters themselves.
        // No second mutable history or inference artifact is needed to resume.
        let best = if let Some(weights) = best {
            let net = RowNetwork::from_weights(&weights, model::pool(settings.threads)?);
            let (scores, data) = score(
                &net,
                profile,
                &recipe.targets,
                &recipe.data.validation,
                settings.batch_size,
                identity.decoded_rmse.as_ref(),
            )?;
            ensure!(
                data == identity.inputs.validation
                    && scores.decoded.map(|s| s.observed) == progress.last.map(|s| s.observed)
                    && scores.loss(recipe.primary()?, settings.selection_metric)?
                        == stopping.best_score,
                "selected score or validation data changed"
            );
            Some((weights, scores.heads))
        } else {
            None
        };
        Ok(Run {
            recipe,
            profile,
            optimizer,
            best,
            stopping,
            decoded: identity.decoded_rmse.as_ref(),
            last: progress.last,
            net: Trainer::load(weights, settings.threads)?,
            steps: progress.steps,
            skipped: progress.skipped,
            cursor: progress.cursor,
        })
    }
}
