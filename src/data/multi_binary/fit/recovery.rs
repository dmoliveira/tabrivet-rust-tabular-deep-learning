//! Native multi-binary recovery. Only the selected inference file is shared
//! with the single-file training path.
mod checkpoint;
#[cfg(test)]
mod tests;
use super::*;
use crate::storage::{self, run};
use std::{
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

/// Invocation controls for [`train_run`]. Checkpoint intervals come from
/// `recipe.training`. Pauses count physical batches, including empty updates.
#[derive(Default, Clone, Copy)]
pub struct RunOptions<'a> {
    pub resume: bool,
    pub max_batches: Option<u64>,
    pub interrupt: Option<&'a AtomicBool>,
}

/// State at a committed batch boundary. Validation refers to the selected
/// epoch. Before the first validation it is empty and there is no export.
#[derive(Debug, Serialize)]
pub struct RunReport<M = SelectionMetric> {
    pub status: Status,
    pub checkpoint: PathBuf,
    pub recovered_previous: bool,
    pub best_model: Option<PathBuf>,
    pub primary: String,
    pub selection_metric: M,
    pub steps: u64,
    pub skipped_batches: u64,
    pub completed_epochs: u32,
    pub rows_in_epoch: u64,
    pub best_epoch: Option<u32>,
    pub best_score: Option<f64>,
    pub validation: Vec<Scores>,
    pub inputs: Inputs,
}

// Bind both generations to one immutable run. A changed recipe must
// never become an excuse to roll back to a different generation.
#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Identity {
    version: u32,
    inputs: Inputs,
    signature: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decoded_rmse: Option<DecodedRmse>,
}

impl Identity {
    fn new(
        recipe: &Recipe,
        profile: &Profile,
        inputs: Inputs,
        decoded: Option<&DecodedRmse>,
    ) -> Result<Self> {
        inputs.validate_record(Task::Binary, recipe.training.epochs)?;
        let mut hash = storage::DigestStream::new(std::io::sink());
        hash.write_all(b"tabrivet_multi_binary_run_v1\0")?;
        serde_json::to_writer(
            &mut hash,
            &(profile, &recipe.targets, &recipe.training, &inputs),
        )?;
        // Preserve existing primary-only signatures byte for byte.
        if let Some(spec) = decoded {
            hash.write_all(b"\0decoded_rmse\0")?;
            serde_json::to_writer(&mut hash, spec)?;
        }
        Ok(Self {
            version: 1,
            inputs,
            signature: hash.finish().1,
            decoded_rmse: decoded.cloned(),
        })
    }
}

/// Start in a new directory or continue a committed multi-binary fit.
/// Supply the same recipe on resume. The reader refits preprocessing and
/// checks both complete CSVs before changing any files. `@run/` selects
/// the guarded run root. Use [`train`] for a single inference file.
pub fn train_run(recipe: &Recipe, dir: &Path, options: RunOptions<'_>) -> Result<RunReport> {
    train_with(recipe, dir, options, &recipe.training.selection_metric)
}

pub(super) fn train_with<M: Monitor>(
    recipe: &Recipe,
    dir: &Path,
    options: RunOptions<'_>,
    monitor: &M,
) -> Result<RunReport<M::Summary>> {
    ensure!(
        options.max_batches != Some(0),
        "max-batches must be positive"
    );
    let kind = run::Kind::MultiBinary {
        decoded: monitor.spec().is_some(),
    };
    run::within(dir, kind, |dir| {
        let primary = recipe.primary()?;
        ensure!(
            options.resume || !dir.try_exists()?,
            "run already exists; use --resume"
        );
        let (profile, inputs) = inspect(recipe, primary, monitor.spec())?;
        let identity = Identity::new(recipe, &profile, inputs, monitor.spec())?;
        let interrupted = || {
            options
                .interrupt
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
        };
        ensure!(!interrupted(), "input check interrupted, run unchanged");
        let _writer = run::lock(dir, !options.resume)?;
        let manifest = dir.join("multi-binary.json");
        let latest = dir.join("latest.safetensors");
        let previous = dir.join("previous.safetensors");
        let model = dir.join("best.safetensors");
        for path in [&manifest, &latest, &previous, &model] {
            run::file(path)?;
            ensure!(!path.is_symlink(), "unexpected link in multi-binary run");
        }
        let (mut state, recovered_previous) = if options.resume {
            let stored: Identity = storage::read_sidecar(&manifest, "multi-binary run")?;
            ensure!(
                stored.decoded_rmse == identity.decoded_rmse,
                "decoded RMSE monitor differs from multi-binary run; check reference, target order, levels and weighting"
            );
            ensure!(
                stored == identity,
                "recipe, fitted profile or inputs differ from multi-binary run"
            );
            let restore = |path: &Path| checkpoint::load(path, recipe, &profile, &identity);
            let (saved, fallback) = match restore(&latest) {
                Ok(saved) => (saved, false),
                Err(error) => {
                    // An inaccessible volume is not a corrupt checkpoint.
                    if let Some(io) = error.downcast_ref::<std::io::Error>()
                        && io.kind() != std::io::ErrorKind::NotFound
                    {
                        return Err(error);
                    }
                    (restore(&previous).with_context(|| {
                        format!("no usable multi-binary checkpoint. Latest error: {error:#}. Previous error")
                    })?, true)
                }
            };
            (saved.restore(recipe, &profile, &identity)?, fallback)
        } else {
            let state = Run::new(recipe, &profile, identity.decoded_rmse.as_ref())?;
            storage::atomic(&manifest, false, |f| {
                Ok(serde_json::to_writer(f, &identity)?)
            })?;
            (state, false)
        };
        if !options.resume || recovered_previous {
            // Never copy a damaged latest over the last usable generation.
            checkpoint::save(&latest, &state, &identity)?;
        }
        let first = state.steps + state.skipped;
        let settings = &recipe.training;
        let status = state.drive(&identity.inputs, primary, |state, updated| {
            let pause = interrupted()
                || options
                    .max_batches
                    .is_some_and(|limit| state.steps + state.skipped - first >= limit);
            let at_step = updated
                && settings.checkpoint_steps > 0
                && state.steps.is_multiple_of(settings.checkpoint_steps);
            let at_epoch = state.cursor == Cursor::default()
                && state
                    .stopping
                    .completed_epochs
                    .is_multiple_of(settings.checkpoint_epochs);
            if pause || at_step || at_epoch || state.status().is_some() {
                storage::backup(&latest, &previous)?;
                checkpoint::save(&latest, state, &identity)?;
            }
            Ok(pause)
        })?;
        // This file is derived. Recreate it even if the last process exited
        // after the final checkpoint, before publishing the selected model.
        let mut report = RunReport {
            status,
            checkpoint: latest,
            recovered_previous,
            best_model: None,
            validation: Vec::new(),
            best_epoch: None,
            best_score: None,
            primary: recipe.schema.target.clone(),
            selection_metric: monitor.summary(state.last, state.stopping),
            completed_epochs: state.stopping.completed_epochs,
            rows_in_epoch: state.cursor.rows(),
            steps: state.steps,
            skipped_batches: state.skipped,
            inputs: identity.inputs.clone(),
        };
        if let Some((weights, scores)) = state.best.take() {
            let epoch = state.stopping.best_epoch;
            report.best_score = Some(state.stopping.best_score);
            drop(state);
            Checkpoint {
                version: 1,
                profile,
                targets: recipe.targets.clone(),
                epoch,
                selection: settings.selection_metric,
                decoded_rmse: identity.decoded_rmse,
            }
            .publish(&model, &weights, true)?;
            report.best_epoch = Some(epoch);
            report.best_model = Some(model);
            report.validation = scores;
        }
        Ok(report)
    })
}
