//! The search owns the order of fits. The trainer owns the one unfinished
//! checkpoint. A completed fit needs only its committed result and verified
//! inference model; recovery never reloads its optimizer or replays its log.
use super::{Grid, SeedResult, TuningPlan, TuningReport};
use crate::{
    Config,
    artifact::{self, Validation},
    data::{HuberThreshold, Inputs, TrainingBuffers},
    storage, train,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{self, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

/// Controls for one invocation, independent of the search and model seeds.
#[derive(Debug, Default, Clone, Copy)]
pub struct TuningOptions<'a> {
    /// Continue the identical incomplete search in the supplied directory.
    pub resume: bool,
    /// Pause after this many additional fits. `None` runs to completion.
    pub max_fits: Option<usize>,
    /// Request a pause at a batch boundary. Interrupting a CSV scan can
    /// return an error before the fit starts; the search remains resumable.
    pub interrupt: Option<&'a AtomicBool>,
}

/// A partial search has no leaderboard or selected model.
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum TuningOutcome {
    Complete(Box<TuningReport>),
    Paused(TuningPause),
}

/// Progress at a fit limit or an interrupt. Counts include prior sessions.
#[derive(Debug, Serialize)]
pub struct TuningPause {
    pub status: &'static str,
    /// Total fit count from the original plan.
    pub fits: usize,
    pub completed_fits: usize,
    /// One-based full-grid trial number of the first unfinished fit.
    pub next_trial: usize,
    pub next_seed: u64,
}

/// How a fit in the final leaderboard used previous work.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FitRecovery {
    /// Read the committed result and verified model without training.
    Reused,
    /// Restored an unfinished fit from its training checkpoint.
    Resumed,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Identity {
    version: u8,
    fits: usize,
    plan_sha256: String,
}

fn digest(value: &impl Serialize) -> Result<String> {
    let mut writer = storage::DigestWriter::new(io::sink());
    serde_json::to_writer(&mut writer, value)?;
    Ok(writer.finish().1)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    inputs: Inputs,
    best: Validation,
    completed_epochs: u32,
    elapsed_seconds: f64,
    content_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    result: Record,
    binding_sha256: String,
}

impl Receipt {
    fn save(path: &Path, id: &str, result: Record) -> Result<Record> {
        let receipt = Self {
            binding_sha256: digest(&(id, &result))?,
            result,
        };
        let bytes = serde_json::to_vec(&receipt)?;
        ensure!(bytes.len() <= 4096, "oversized tuning result");
        storage::atomic(path, false, |f| Ok(f.write_all(&bytes)?))?;
        Ok(receipt.result)
    }

    fn load(path: &Path, id: &str, config: &Config) -> Result<Record> {
        let receipt: Self = storage::read_sidecar(path, "tuning result")?;
        let r = receipt.result;
        ensure!(
            digest(&(id, &r))? == receipt.binding_sha256,
            "tuning result checksum mismatch"
        );
        let settings = &config.training;
        r.inputs
            .validate_record(config.schema.task, settings.epochs)?;
        r.best
            .metrics
            .validate_record(&config.schema, &r.inputs.validation)?;
        ensure!(
            (1..=settings.epochs).contains(&r.completed_epochs)
                && (1..=r.completed_epochs).contains(&r.best.epoch)
                && r.elapsed_seconds >= 0.,
            "invalid tuning result"
        );
        let stale = r.completed_epochs - r.best.epoch;
        ensure!(
            (r.completed_epochs == settings.epochs
                && (settings.patience == 0 || stale <= settings.patience))
                || (settings.patience > 0 && stale == settings.patience),
            "unfinished tuning result"
        );
        Ok(r)
    }
}

// Before changing any files, require a contiguous prefix of receipts,
// followed by at most one fit which can still need checkpoint recovery.
fn prefix(root: &Path, plan: &TuningPlan) -> Result<usize> {
    let mut count = 0;
    let mut unfinished = false;
    for trial in &plan.trials {
        let dir = root.join(format!("trial-{:03}", trial.number));
        ensure!(!dir.is_symlink(), "expected a local trial directory");
        for seed in &plan.seeds {
            let run = dir.join(format!("seed-{seed}"));
            ensure!(!run.is_symlink(), "expected a local fit directory");
            if !run.try_exists()? {
                unfinished = true;
                continue;
            }
            ensure!(
                !unfinished,
                "existing fits must form a prefix of the search"
            );
            for name in [
                "config.toml",
                "run.lock",
                "latest.safetensors",
                "previous.safetensors",
                "best.safetensors",
                "tuning.json",
                "result.json",
            ] {
                ensure!(
                    !run.join(name).is_symlink(),
                    "unexpected symlink in tuning fit: {name}"
                );
            }
            if run.join("result.json").try_exists()? {
                count += 1;
            } else {
                unfinished = true;
            }
        }
    }
    let selected = root.join("selected.yaml");
    ensure!(
        !selected.is_symlink() && (count == plan.fits || !selected.try_exists()?),
        "unexpected selected.yaml in unfinished search"
    );
    Ok(count)
}

pub(super) struct Fit {
    pub inputs: Inputs,
    pub buffers: TrainingBuffers,
    pub huber: Option<HuberThreshold>,
    pub result: SeedResult,
}

pub(super) struct Search<'a> {
    root: &'a Path,
    _lock: File,
    identity: Identity,
    options: TuningOptions<'a>,
    prior: usize,
    completed: usize,
}

impl<'a> Search<'a> {
    pub(super) fn open(
        root: &'a Path,
        base: &Config,
        grid: &Grid,
        plan: &TuningPlan,
        options: TuningOptions<'a>,
    ) -> Result<Self> {
        ensure!(options.max_fits != Some(0), "max-fits must be positive");
        let identity = Identity {
            version: 1,
            fits: plan.fits,
            // Include even undrawn axes, seed order and the resolved device.
            plan_sha256: digest(&(
                base,
                grid,
                plan,
                base.training.device.resolve()?,
                cfg!(feature = "torch"),
            ))?,
        };
        if !options.resume {
            if let Some(parent) = root.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::create_dir(root)
                .with_context(|| format!("choose a new tuning directory: {}", root.display()))?;
        }
        let lock = root.join("search.lock");
        let manifest = root.join("search.json");
        ensure!(
            !root.is_symlink() && !lock.is_symlink() && !manifest.is_symlink(),
            "expected a local tuning directory"
        );
        let lock = File::options()
            .read(true)
            .write(true)
            .create_new(!options.resume)
            .open(lock)
            .context("missing search.lock, expected a resumable tuning directory")?;
        lock.try_lock().context("tuning search already in use")?;
        let prior = if options.resume {
            let report = root.join("report.json");
            ensure!(
                !report.is_symlink() && !report.try_exists()?,
                "tuning search already complete"
            );
            let saved: Identity = storage::read_sidecar(&manifest, "tuning plan")?;
            ensure!(
                identity == saved,
                "tuning plan differs from the saved search"
            );
            prefix(root, plan)?
        } else {
            storage::atomic(&manifest, false, |f| {
                Ok(serde_json::to_writer(f, &identity)?)
            })?;
            0
        };
        Ok(Self {
            root,
            _lock: lock,
            identity,
            options,
            prior,
            completed: 0,
        })
    }

    pub(super) fn pause(&self, next_trial: usize, next_seed: u64) -> TuningPause {
        TuningPause {
            status: "paused",
            fits: self.identity.fits,
            completed_fits: self.completed,
            next_trial,
            next_seed,
        }
    }

    fn interrupted(&self) -> bool {
        self.options
            .interrupt
            .is_some_and(|v| v.load(Ordering::Relaxed))
    }

    fn reuse(
        &self,
        run: &Path,
        config: &Config,
        expected: train::SearchFit<'_>,
    ) -> Result<(Record, TrainingBuffers, Option<HuberThreshold>)> {
        ensure!(!self.interrupted(), "tuning input check interrupted");
        let lock = File::open(run.join("run.lock"))?;
        lock.try_lock_shared()
            .context("tuning fit already in use")?;
        let r = Receipt::load(&run.join("result.json"), expected.id, config)?;
        ensure!(
            Config::load(&run.join("config.toml"))? == *config,
            "saved fit differs from tuning plan"
        );
        if let Some(inputs) = expected.inputs {
            ensure!(*inputs == r.inputs, "tuning inputs changed between fits");
        } else {
            // One byte-level check for the entire reused prefix. Newly
            // trained fits check their own scans against this identity.
            r.inputs.verify(config, |_| {
                ensure!(!self.interrupted(), "tuning input check interrupted");
                Ok(())
            })?;
        }
        let info = artifact::inspect(&run.join("best.safetensors"))?;
        let profile = info.header.profile;
        ensure!(
            info.content_sha256 == r.content_sha256
                && info.header.progress.is_none()
                && profile.model == config.model
                && profile.schema == config.schema,
            "saved model differs from tuning result"
        );
        let buffers = profile.training_buffers(&config.training)?;
        let huber = profile.huber_threshold(&config.training)?;
        Ok((r, buffers, huber))
    }

    pub(super) fn fit(
        &mut self,
        config: &Config,
        trial: usize,
        inputs: Option<&Inputs>,
    ) -> Result<Option<Fit>> {
        let seed = config.training.seed;
        let run = self.root.join(format!("trial-{trial:03}/seed-{seed}"));
        let id = digest(&(&self.identity, trial, seed))?;
        let expected = train::SearchFit { id: &id, inputs };
        let (record, buffers, huber, recovery) = if self.completed < self.prior {
            let (r, buffers, huber) = self.reuse(&run, config, expected)?;
            (r, buffers, huber, Some(FitRecovery::Reused))
        } else {
            let added = self.completed - self.prior;
            if self.interrupted() || self.options.max_fits == Some(added) {
                return Ok(None);
            }
            let existing = self.options.resume && added == 0 && run.try_exists()?;
            let opts = train::Options {
                interrupt: self.options.interrupt,
                ..Default::default()
            };
            let (report, exported) = if existing {
                train::restore(&run, None, opts, Some((config, expected)))?
            } else {
                train::start(config, &run, None, opts, Some(expected))?
            };
            if report.status == train::Status::Paused {
                return Ok(None);
            }
            let result = Record {
                inputs: report.inputs,
                best: report.best.context("missing validation score")?,
                completed_epochs: report.completed_epochs,
                elapsed_seconds: report.elapsed_seconds,
                content_sha256: exported.context("missing best model")?,
            };
            let saved = Receipt::save(&run.join("result.json"), &id, result)?;
            (
                saved,
                report.buffers,
                report.huber,
                existing.then_some(FitRecovery::Resumed),
            )
        };
        self.completed += 1;
        Ok(Some(Fit {
            inputs: record.inputs,
            buffers,
            huber,
            result: SeedResult {
                seed,
                best_epoch: record.best.epoch,
                completed_epochs: record.completed_epochs,
                score: record.best.metrics.score(),
                metrics: record.best.metrics,
                elapsed_seconds: record.elapsed_seconds,
                recovery,
                model: run.join("best.safetensors"),
            },
        }))
    }
}
