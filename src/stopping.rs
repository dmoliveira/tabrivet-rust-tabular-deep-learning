//! Compare stopping rules on one recorded curve, including in inference-only builds.
mod log;

use crate::{
    Config, Metrics, Task,
    config::{self, MAX_GRID, StoppingPreview, StoppingRule},
    data::Inputs,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

/// Replay all pairs of margins and patience values, in that order.
///
/// Empty slices inherit the saved setting. Supply distinct values and at
/// most 256 combinations. The reader scans `metrics.jsonl` once, keeping
/// just the selected metrics per rule. It needs `config.toml`, but neither
/// the original CSVs nor the model files. An existing `run.lock` must be
/// available for shared reading.
///
/// ```no_run
/// use tabrivet::{StoppingGrid, StoppingOutcome};
/// let grid = StoppingGrid {
///     min_delta: &[0., 0.01], patience: &[5, 0], epochs: None,
/// };
/// let report = grid.preview("runs/diner-stopping/trial-001/seed-123")?;
/// for trial in report.previews {
///     match trial.outcome {
///         StoppingOutcome::Decided { preview, .. } =>
///             println!("Selected {} of {}", preview.best_epoch, preview.completed_epochs),
///         StoppingOutcome::InsufficientHistory { required_epoch } =>
///             println!("Need validation at epoch {required_epoch}"),
///     }
/// }
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct StoppingGrid<'a> {
    /// Absolute, finite, nonnegative margins in selection loss units.
    pub min_delta: &'a [f64],
    /// Epochs to wait after an improvement. Zero disables early stopping.
    pub patience: &'a [u32],
    /// Total passes to allow. Defaults to the last recorded limit, including resumes.
    pub epochs: Option<u32>,
}

/// An offline decision or the first missing observation. A short log never
/// substitutes its last observed epoch for a stopping point.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum StoppingOutcome {
    Decided {
        #[serde(flatten)]
        preview: StoppingPreview,
        /// Validation metrics at the chosen epoch, not held-out scores.
        metrics: Metrics,
    },
    InsufficientHistory {
        /// The next validation loss needed. More may be needed after it.
        required_epoch: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StoppingTrial {
    /// Raw ROC AUC at the chosen epoch when a decision is available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roc_auc: Option<f64>,
    pub min_delta: f64,
    pub patience: u32,
    #[serde(flatten)]
    pub outcome: StoppingOutcome,
}

/// Source identities and decisions, in request order. No winner is selected.
#[derive(Debug, Serialize)]
pub struct StoppingReport {
    pub task: Task,
    /// Loss minimized by every rule, including `1 - ndcg_at_10` for ranking.
    pub metric: &'static str,
    pub seed: u64,
    /// Identities from the start event. The data files are not reopened.
    pub inputs: Inputs,
    /// SHA-256 of the complete log bytes, including line endings.
    pub log_sha256: String,
    pub recorded_epochs: u32,
    pub recorded_epoch_limit: u32,
    pub recorded_min_delta: f64,
    pub recorded_patience: u32,
    /// Limit used for the previews.
    pub epoch_limit: u32,
    pub previews: Vec<StoppingTrial>,
}

struct Candidate {
    roc_auc: Option<f64>,
    rule: StoppingRule,
    preview: StoppingPreview,
    metrics: Option<Metrics>,
}

impl Candidate {
    fn finish(self, limit: u32) -> StoppingTrial {
        let preview = self.preview;
        let outcome = if preview.early_stopped || preview.completed_epochs == limit {
            StoppingOutcome::Decided {
                preview,
                metrics: self
                    .metrics
                    .expect("a decision requires at least one epoch"),
            }
        } else {
            StoppingOutcome::InsufficientHistory {
                required_epoch: preview.completed_epochs + 1,
            }
        };
        StoppingTrial {
            roc_auc: if matches!(outcome, StoppingOutcome::Decided { .. }) {
                self.roc_auc
            } else {
                None
            },
            min_delta: self.rule.min_delta,
            patience: self.rule.patience,
            outcome,
        }
    }
}

impl StoppingGrid<'_> {
    /// Read an idle run. Malformed events, missing or repeated epochs,
    /// inconsistent saved choices and rollbacks across logged epochs are
    /// errors. A valid but incomplete prefix is handled per combination.
    /// See [`crate::config::Training::preview_stopping`] for raw losses.
    pub fn preview(&self, run: impl AsRef<Path>) -> Result<StoppingReport> {
        let run = run.as_ref();
        let _lock = log::lock(run)?;
        let config: Config =
            config::read_settings(&run.join("config.toml")).context("reading saved config.toml")?;
        config.validate()?;
        let saved = &config.training;
        let mut margins = self.min_delta;
        let mut waits = self.patience;
        if margins.is_empty() {
            margins = std::slice::from_ref(&saved.min_delta);
        }
        if waits.is_empty() {
            waits = std::slice::from_ref(&saved.patience);
        }
        ensure!(
            margins.len().saturating_mul(waits.len()) <= MAX_GRID,
            "grid exceeds {MAX_GRID} previews"
        );
        config::distinct("min_delta", margins)?;
        config::distinct("patience", waits)?;
        let mut candidates = Vec::with_capacity(margins.len() * waits.len());
        for &min_delta in margins {
            for &patience in waits {
                let rule = StoppingRule {
                    min_delta,
                    patience,
                };
                rule.validate(self.epochs.unwrap_or(saved.epochs))?;
                candidates.push(Candidate {
                    roc_auc: None,
                    rule,
                    preview: StoppingPreview::EMPTY,
                    metrics: None,
                });
            }
        }
        let log = log::read(run, &config, |epoch, metrics, roc_auc| {
            // An implicit limit can still be extended by a later resume.
            if self.epochs.is_some_and(|cap| epoch > cap) {
                return;
            }
            let score = roc_auc.map_or_else(|| metrics.score(), |a| 1. - a);
            for c in &mut candidates {
                if !c.preview.early_stopped && c.preview.observe(c.rule, score) {
                    c.metrics = Some(metrics.clone());
                    c.roc_auc = roc_auc;
                }
            }
        })?;
        let epoch_limit = self.epochs.unwrap_or(log.limit);
        Ok(StoppingReport {
            task: config.schema.task,
            metric: saved.selection_metric.loss_name(config.schema.task),
            seed: saved.seed,
            inputs: log.inputs,
            log_sha256: log.sha256,
            recorded_epochs: log.epochs,
            recorded_epoch_limit: log.limit,
            recorded_min_delta: saved.min_delta,
            recorded_patience: saved.patience,
            epoch_limit,
            previews: candidates
                .into_iter()
                .map(|c| c.finish(epoch_limit))
                .collect(),
        })
    }
}
