//! One writer per run. An update becomes resumable only when its parameters,
//! optimizer, validation state and next input position have committed together.
mod stopping;
mod tuning;

use crate::{
    artifact::{self, Header, Progress, Validation},
    config::Config,
    data::{self, Cursor, Epoch, Profile},
    device::Backend,
    metrics::{self, Metrics},
    model::{AdamW, Tensor, Trainer, TrainingStep},
    storage,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::json;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

/// Invocation controls. These do not modify the stored training recipe.
#[derive(Default)]
pub struct Options<'a> {
    /// Override the configured device or the device recorded in a checkpoint.
    pub device: Option<Backend>,
    /// Maximum additional optimizer updates in this invocation.
    pub max_steps: Option<u64>,
    /// Set from another thread to request a pause at a batch boundary.
    /// An interrupt during preflight cancels the scan before training begins.
    pub interrupt: Option<&'a AtomicBool>,
    /// Also print training progress to standard error.
    pub verbose: bool,
}

impl Options<'_> {
    fn check_interrupt(&self) -> Result<()> {
        ensure!(
            !self
                .interrupt
                .is_some_and(|stop| stop.load(Ordering::Relaxed)),
            "input check interrupted, training state unchanged"
        );
        Ok(())
    }

    fn check(&self) -> Result<()> {
        ensure!(self.max_steps != Some(0), "max-steps must be positive");
        Ok(())
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Completed,
    EarlyStopped,
    Paused,
}

/// Durable writes inside this invocation's training loop. Excludes the
/// initial checkpoint and any repairs before a resumed loop starts.
#[derive(Debug, Default, Serialize)]
pub struct Saves {
    /// Recovery checkpoints, including rotation of the previous generation.
    pub checkpoints: u64,
    /// New validation-selected inference bundles.
    pub exports: u64,
    /// Wall time spent on both kinds of writes, included in [`Report::elapsed_seconds`].
    pub elapsed_seconds: f64,
}

/// Final state of one invocation. Counts cover the whole run unless labeled.
#[derive(Debug, Serialize)]
pub struct Report {
    /// When set, validation metrics use unscaled transformed targets.
    #[serde(skip_serializing_if = "crate::config::zero")]
    pub validation_target_transform: crate::TargetTransform,
    pub status: Status,
    pub device: Backend,
    /// Training and validation identities recorded by the initial scan.
    pub inputs: data::Inputs,
    /// Logical input budgets, distinct from the process peak below.
    pub buffers: data::TrainingBuffers,
    /// Huber transition in fitted and original units, when enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub huber: Option<data::HuberThreshold>,
    pub updates: u64,
    /// Batches with no positive row weight, counted across the whole run.
    #[serde(skip_serializing_if = "crate::config::zero")]
    pub skipped_zero_batches: u64,
    pub completed_epochs: u32,
    pub rows_in_epoch: u64,
    /// Checkpoint selected with [`crate::config::Training::min_delta`].
    pub best: Option<Validation>,
    /// Most recent validation result, which may beat `best` by a small amount.
    pub last: Option<Metrics>,
    /// Higher is better; present only with ROC selection after validation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_roc_auc: Option<f64>,
    /// Available after the first complete epoch and validation pass.
    pub best_model: Option<PathBuf>,
    pub checkpoint: PathBuf,
    /// True after recovering from the previous generation of the checkpoint.
    pub recovered_previous: bool,
    /// Training rows processed since this invocation began.
    pub rows_this_invocation: u64,
    /// Training, validation and checkpoint time, excluding input preflight.
    pub elapsed_seconds: f64,
    /// Checkpoints and model exports during this invocation's training loop.
    pub saves: Saves,
    /// Process-wide peak RAM through this invocation, including preflight.
    #[serde(flatten)]
    pub memory: crate::ProcessMemory,
}

struct Run<'a> {
    path: &'a Path,
    _lock: File,
    events: File,
    preserve_previous: bool,
    // Keep the digest already calculated by the exporter. A search can
    // commit this identity without rereading a potentially large model.
    exported: Option<String>,
    pending_export: bool,
    tuning: Option<tuning::Binding>,
}

impl<'a> Run<'a> {
    fn lock(path: &Path, create: bool) -> Result<File> {
        if create {
            if let Some(dir) = path.parent() {
                storage::run::parents(dir)?;
            }
            fs::create_dir(path).with_context(|| {
                format!(
                    "cannot create run {}. Use a new directory or resume an existing run",
                    path.display()
                )
            })?;
        }
        storage::run::file(&path.join("run.lock"))?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .truncate(false)
            .open(path.join("run.lock"))
            .context("missing run.lock, expected a TabRivet run")?;
        lock.try_lock()
            .context("run already in use or filesystem locking unavailable")?;
        Ok(lock)
    }

    // A compatible resume can recreate a lost log, but rejecting a different
    // recipe must leave the directory untouched. Hold the lock throughout.
    fn open(path: &'a Path, lock: File, create: bool) -> Result<Self> {
        let log = path.join("metrics.jsonl");
        storage::run::file(&log)?;
        ensure!(!log.is_symlink(), "metrics log cannot be a symlink");
        let mut events = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(log)?;
        ensure!(
            events.metadata()?.is_file(),
            "expected a regular metrics log"
        );
        events.seek(SeekFrom::End(0))?;
        Ok(Self {
            path,
            _lock: lock,
            events,
            preserve_previous: create,
            exported: None,
            pending_export: false,
            tuning: None,
        })
    }

    fn log(&mut self, event: serde_json::Value) -> Result<()> {
        let mut line = serde_json::to_vec(&event)?;
        line.push(b'\n');
        self.events
            .write_all(&line)
            .context("cannot append to metrics.jsonl")?;
        Ok(())
    }

    fn log_progress(&mut self, mut event: serde_json::Value, skipped: u64) -> Result<()> {
        if skipped > 0 {
            event["skipped_zero_batches"] = skipped.into();
        }
        self.log(event)
    }

    // A hard kill can leave the last event without its newline or only partly
    // written. Never scan a long experiment's entire history on resume.
    fn repair_log_tail(&mut self) -> Result<()> {
        let len = self.events.metadata()?.len();
        let n = len.min(8192);
        let mut tail = vec![0; n as usize];
        self.events.seek(SeekFrom::Start(len - n))?;
        self.events.read_exact(&mut tail)?;
        let start = tail.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        let fragment = &tail[start..];
        if fragment.is_empty() {
            return Ok(());
        }
        ensure!(start != 0 || n == len, "oversized incomplete metrics event");
        if serde_json::from_slice::<serde_json::Value>(fragment)
            .is_ok_and(|event| event["event"].is_string())
        {
            self.events.write_all(b"\n")?;
        } else {
            self.events.set_len(len - fragment.len() as u64)?;
            self.events.seek(SeekFrom::End(0))?;
            self.log(json!({"event":"log_repaired","discarded_bytes":fragment.len()}))?;
        }
        Ok(())
    }

    fn checkpoint(&mut self, state: &Session) -> Result<()> {
        let latest = self.path.join("latest.safetensors");
        storage::run::file(&latest)?;
        if !self.preserve_previous {
            storage::backup(&latest, &self.path.join("previous.safetensors"))?;
        }
        let header = Header::new(state.profile.clone(), Some(state.p.clone()));
        artifact::save_with(
            &latest,
            &header,
            &state.net.weights,
            Some(&state.opt),
            state.best.as_deref(),
            |digest| {
                if let Some(binding) = &mut self.tuning {
                    binding.prepare(self.path, digest)?;
                }
                Ok(())
            },
        )?;
        self.preserve_previous = false;
        Ok(())
    }

    fn export(&mut self, state: &Session) -> Result<()> {
        if let Some(weights) = &state.best {
            let header = Header::new(state.profile.clone(), None);
            self.exported = Some(artifact::save(
                &self.path.join("best.safetensors"),
                &header,
                weights,
                None,
                None,
            )?);
        }
        Ok(())
    }

    // A validation improvement can predate this save. Publish its model
    // only once the checkpoint containing those weights has committed.
    fn commit(&mut self, state: &Session, saves: &mut Saves) -> Result<()> {
        let start = Instant::now();
        self.checkpoint(state)
            .context("cannot commit training checkpoint")?;
        saves.checkpoints += 1;
        if self.pending_export {
            self.export(state)?;
            self.pending_export = false;
            saves.exports += 1;
        }
        saves.elapsed_seconds += start.elapsed().as_secs_f64();
        Ok(())
    }
}

struct Session {
    profile: Profile,
    net: Trainer,
    opt: AdamW,
    best: Option<Vec<Tensor>>,
    p: Progress,
}

impl Session {
    fn validate(&mut self, path: &Path) -> Result<bool> {
        #[cfg(feature = "torch")]
        let net = &self.net;
        #[cfg(not(feature = "torch"))]
        let net = &self.net.scorer();
        let size = self.p.settings.batch_size;
        let (metrics, auc) = match self.p.settings.selection_metric {
            crate::SelectionMetric::TaskDefault => {
                (metrics::validation(net, &self.profile, path, size)?, None)
            }
            crate::SelectionMetric::RocAuc => {
                let r = metrics::classification_report(
                    net,
                    &self.profile,
                    path,
                    size,
                    Default::default(),
                )?;
                (
                    r.metrics,
                    Some(
                        r.roc_auc
                            .context("ROC AUC is undefined with one validation class")?,
                    ),
                )
            }
        };
        ensure!(
            metrics.rows() == self.p.inputs.validation.rows,
            "validation row count changed during training"
        );
        let improved = self.p.finish_epoch(metrics, auc);
        if improved {
            self.best = Some(self.net.snapshot()?);
        }
        Ok(improved)
    }

    fn run(
        mut self,
        config: &Config,
        run: &mut Run<'_>,
        opts: &Options<'_>,
        recovered: bool,
    ) -> Result<Report> {
        let start = Instant::now();
        let first_step = self.p.updates;
        let mut processed = 0u64;
        let mut saves = Saves::default();
        let total = self.p.inputs.train.rows;
        let settings = &config.training;
        // Keep the user's original units in the checkpoint. Resolve once per
        // invocation against the saved transform, including on resume.
        let huber = self.profile.huber_threshold(settings)?;
        let mut shuffle = data::Shuffle::new(&self.profile, settings, total);
        let status = 'training: loop {
            if let Some(status) = self.p.status() {
                break status;
            }
            let mut epoch = Epoch::new(
                &config.data.train,
                &self.profile,
                settings,
                self.p.completed_epochs,
                self.p.cursor,
                &mut shuffle,
            )?;
            while let Some((batch, next)) = epoch.next()? {
                let loss = if let Some(step) =
                    TrainingStep::for_batch(settings, self.p.updates, huber, batch)?
                {
                    let loss = self.net.backward(&self.profile, batch, step)?;
                    self.opt.step(&mut self.net, settings, self.p.updates + 1)?;
                    self.p.updates += 1;
                    Some(loss)
                } else {
                    // No forward pass, moment update, decay or schedule step.
                    // Cursor, interrupt handling and end-of-epoch work still apply.
                    self.p.skipped_zero_batches += 1;
                    None
                };
                self.p.cursor = next;
                processed += batch.y.len() as u64;
                let position = self.p.rows_in_epoch();
                ensure!(
                    position <= total,
                    "training row count increased during training"
                );
                let pause = opts
                    .max_steps
                    .is_some_and(|n| self.p.updates - first_step >= n)
                    || opts
                        .interrupt
                        .is_some_and(|stop| stop.load(Ordering::Relaxed));
                let save_step = loss.is_some()
                    && settings.checkpoint_steps > 0
                    && self.p.updates.is_multiple_of(settings.checkpoint_steps);
                if position == total {
                    ensure!(
                        epoch.next()?.is_none(),
                        "training row count changed during training"
                    );
                    let improved = self.validate(&config.data.validation)?;
                    run.pending_export |= improved;
                    let status = self.p.status();
                    let completed = self.p.completed_epochs;
                    let checkpointed = pause
                        || save_step
                        || status.is_some()
                        || completed.is_multiple_of(settings.checkpoint_epochs);
                    if checkpointed {
                        run.commit(&self, &mut saves)?;
                    }
                    let memory = crate::ProcessMemory::capture();
                    let mut event = json!({"event":"epoch","epoch":completed,"updates":self.p.updates,
                        "learning_rate":settings.next_learning_rate(self.p.updates - 1),
                        "peak_rss_bytes":memory.peak_rss_bytes,"checkpointed":checkpointed,
                        "validation":self.p.last,"improved":improved,"elapsed_seconds":start.elapsed().as_secs_f64()});
                    if let Some(auc) = self.p.last_roc_auc {
                        event["roc_auc"] = auc.into();
                    }
                    run.log_progress(event, self.p.skipped_zero_batches)?;
                    if opts.verbose {
                        eprintln!(
                            "epoch {}/{}  update {}  {memory}  {}{}",
                            completed,
                            self.p.epoch_limit,
                            self.p.updates,
                            serde_json::to_string(&self.p.last)?,
                            if improved { "  best" } else { "" }
                        );
                    }
                    if let Some(status) = status {
                        break 'training status;
                    }
                    if pause {
                        break 'training Status::Paused;
                    }
                    continue 'training;
                }
                if pause || save_step {
                    #[cfg(not(feature = "torch"))]
                    let loss = loss.map(|v| v.value()).transpose()?;
                    run.commit(&self, &mut saves)?;
                    let seconds = start.elapsed().as_secs_f64();
                    let rate = processed as f64 / seconds.max(1e-9);
                    let memory = crate::ProcessMemory::capture();
                    let mut event = json!({"event":"checkpoint","updates":self.p.updates,
                        "peak_rss_bytes":memory.peak_rss_bytes,
                        "epoch":self.p.completed_epochs+1,"rows_in_epoch":position,
                        "elapsed_seconds":seconds,"rows_per_second":rate});
                    if let Some(loss) = loss {
                        event["learning_rate"] =
                            settings.next_learning_rate(self.p.updates - 1).into();
                        event["last_batch_loss"] = loss.into();
                    }
                    run.log_progress(event, self.p.skipped_zero_batches)?;
                    if opts.verbose {
                        eprintln!(
                            "saved update {}  {position}/{total} rows  {rate:.0} rows/s  {memory}",
                            self.p.updates
                        );
                    }
                    if pause {
                        break 'training Status::Paused;
                    }
                }
            }
            anyhow::bail!("training CSV ended before its recorded row count");
        };
        let report = Report {
            validation_target_transform: self.profile.schema.target_transform,
            status,
            device: self.p.device,
            updates: self.p.updates,
            skipped_zero_batches: self.p.skipped_zero_batches,
            completed_epochs: self.p.completed_epochs,
            rows_in_epoch: self.p.rows_in_epoch(),
            inputs: self.p.inputs,
            buffers: data::TrainingBuffers::new(&self.profile, settings),
            huber,
            best: self.p.best,
            last: self.p.last,
            last_roc_auc: self.p.last_roc_auc,
            best_model: self
                .best
                .is_some()
                .then(|| run.path.join("best.safetensors")),
            checkpoint: run.path.join("latest.safetensors"),
            recovered_previous: recovered,
            rows_this_invocation: processed,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            saves,
            memory: crate::ProcessMemory::capture(),
        };
        run.log_progress(json!({"event":"stop","status":status,"updates":report.updates,"epoch":report.completed_epochs,
            "peak_rss_bytes":report.memory.peak_rss_bytes,
            "rows_in_epoch":report.rows_in_epoch,"rows_processed":processed,"elapsed_seconds":report.elapsed_seconds}), report.skipped_zero_batches)?;
        Ok(report)
    }
}

/// Fit a CSV experiment and load the best model on CPU for immediate use.
/// Use [`train`] for warm starts, interruption, device overrides and reporting.
///
/// ```no_run
/// use tabrivet::{Config, fit};
/// # fn main() -> anyhow::Result<()> {
/// let config = Config::load("examples/mpg/regression.yaml".as_ref())?;
/// let model = fit(&config, "runs/economy")?;
/// let row = [Some(4.), Some(105.), None, Some(2200.), Some(15.), Some(80.)];
/// println!("{:?}", model.predict_mixed(&row, &[Some("2")])?);
/// # Ok(()) }
/// ```
pub fn fit(config: &Config, run: impl AsRef<Path>) -> Result<crate::Predictor> {
    let report = train(config, run.as_ref(), None, Options::default())?;
    let best = report
        .best_model
        .context("missing validation-selected model")?;
    crate::Predictor::load(&best, Backend::Cpu)
}

/// Start a new run. Warm starts reuse the original preprocessing and weights,
/// intentionally resetting counters and optimizer state.
/// `@run/name` uses the existing absolute `TABRIVET_RUN_ROOT` directory.
pub fn train(
    config: &Config,
    path: &Path,
    from: Option<&Path>,
    opts: Options<'_>,
) -> Result<Report> {
    storage::run::within(path, false, |path| {
        Ok(start(config, path, from, opts, None)?.0)
    })
}

/// Bind a search checkpoint to its planned trial and seed. From the
/// second fit onward the first fit also determines both input hashes.
pub(crate) struct SearchFit<'a> {
    pub id: &'a str,
    pub inputs: Option<&'a data::Inputs>,
}

pub(crate) fn start(
    config: &Config,
    path: &Path,
    from: Option<&Path>,
    opts: Options<'_>,
    search: Option<SearchFit<'_>>,
) -> Result<(Report, Option<String>)> {
    opts.check()?;
    config.validate()?;
    ensure!(
        !path.try_exists()?,
        "run already exists, resume it or choose a new directory"
    );
    let device = opts.device.unwrap_or(config.training.device).resolve()?;
    #[cfg(feature = "torch")]
    let backend = device.device()?;
    #[cfg(not(feature = "torch"))]
    let backend = config.training.threads;
    // Reject an incompatible warm start before a potentially multi-GB scan.
    let initial = from
        .map(artifact::load)
        .transpose()?
        .map(|bundle| (bundle.header.profile, bundle.weights));
    #[cfg(feature = "torch")]
    tch::set_num_threads(config.training.threads as i32);
    let frozen = initial.as_ref().map(|(profile, _)| profile);
    let scan = data::inspect_with(config, frozen, |split, rows| {
        opts.check_interrupt()?;
        if opts.verbose && rows.is_multiple_of(8388608) {
            eprintln!("checking {split} data  {rows} rows");
        }
        Ok(())
    })?;
    opts.check_interrupt()?;
    ensure!(
        search
            .as_ref()
            .and_then(|s| s.inputs)
            .is_none_or(|inputs| *inputs == scan.inputs),
        "tuning inputs changed between fits"
    );
    if opts.verbose {
        eprintln!(
            "ready  {} training rows  {} validation rows  {device:?}",
            scan.inputs.train.rows, scan.inputs.validation.rows
        );
    }
    let profile = scan.profile;
    let net = if let Some((_, weights)) = initial {
        #[cfg(feature = "torch")]
        let net = Trainer::load(weights, backend, true)?;
        #[cfg(not(feature = "torch"))]
        let net = Trainer::load(weights, backend)?;
        net
    } else {
        Trainer::new(&profile, config.training.seed, backend)?
    };
    let opt = AdamW::new(&net)?;
    let p = Progress {
        settings: config.training.clone(),
        device,
        inputs: scan.inputs,
        epoch_limit: config.training.epochs,
        completed_epochs: 0,
        updates: 0,
        skipped_zero_batches: 0,
        best: None,
        last: None,
        last_roc_auc: None,
        cursor: Cursor::default(),
    };
    let state = Session {
        profile,
        net,
        opt,
        best: None,
        p,
    };
    let mut resolved = config.clone();
    resolved.data.train = resolved.data.train.canonicalize()?;
    resolved.data.validation = resolved.data.validation.canonicalize()?;
    let mut run = Run::open(path, Run::lock(path, true)?, true)?;
    run.tuning = search.map(|s| tuning::Binding::new(s.id));
    resolved.write_new(&path.join("config.toml"))?;
    run.checkpoint(&state)?;
    run.log(json!({"event":"start","device":device,"warm_start":from.is_some(),"seed":config.training.seed,"inputs":state.p.inputs}))?;
    let report = state.run(config, &mut run, &opts, false)?;
    Ok((report, run.exported))
}

/// Restore the last complete generation. Validate input content and settings
/// before taking an optimizer step. A changed dataset requires a fresh run.
/// Supports the same `@run/` paths as [`train`].
pub fn resume(path: &Path, epochs: Option<u32>, opts: Options<'_>) -> Result<Report> {
    storage::run::within(path, false, |path| Ok(restore(path, epochs, opts, None)?.0))
}

// A paused tuning fit must still be the planned fit, even when its
// checkpoint and config are individually valid. Check under the writer
// lock before repairing, exporting or advancing anything.
pub(crate) fn restore(
    path: &Path,
    epochs: Option<u32>,
    opts: Options<'_>,
    expected: Option<(&Config, SearchFit<'_>)>,
) -> Result<(Report, Option<String>)> {
    opts.check()?;
    let lock = Run::lock(path, false)?;
    for file in [
        "config.toml",
        "latest.safetensors",
        "previous.safetensors",
        "best.safetensors",
    ] {
        storage::run::file(&path.join(file))?;
    }
    let config = Config::load(&path.join("config.toml"))?;
    let checkpoint = |file: &str| -> Result<artifact::Loaded> {
        let saved = artifact::load(&path.join(file))?;
        ensure!(
            saved.header.progress.is_some(),
            "expected a training checkpoint in {file}"
        );
        Ok(saved)
    };
    let (saved, recovered) = match checkpoint("latest.safetensors") {
        Ok(saved) => (saved, false),
        Err(error) => {
            let previous = checkpoint("previous.safetensors").with_context(|| {
                format!("no usable checkpoint. Latest error: {error:#}. Previous error")
            })?;
            if opts.verbose {
                eprintln!("latest checkpoint invalid ({error:#}), recovering previous generation");
            }
            (previous, true)
        }
    };
    let profile = saved.header.profile;
    let mut p = saved
        .header
        .progress
        .context("expected a training checkpoint")?;
    ensure!(
        config.schema == profile.schema
            && config.training == p.settings
            && config.model == profile.model,
        "config differs from checkpoint. Use train --from for a new experiment"
    );
    let tuning = if let Some((planned, search)) = expected {
        ensure!(
            *planned == config
                && p.epoch_limit == planned.training.epochs
                && p.device == planned.training.device.resolve()?
                && search.inputs.is_none_or(|source| *source == p.inputs),
            "checkpoint differs from planned tuning fit"
        );
        Some(tuning::Binding::restore(
            path,
            search.id,
            &saved.content_sha256,
        )?)
    } else {
        ensure!(
            !path.join(tuning::FILE).try_exists()?,
            "this checkpoint belongs to a tuning search; use tune --resume on the search directory"
        );
        None
    };
    if let Some(limit) = epochs {
        ensure!(
            (p.epoch_limit..=1_000_000).contains(&limit),
            "epochs can only extend the original limit, up to 1000000"
        );
        p.epoch_limit = limit;
        p.validate(&profile)?;
    }
    p.device = opts.device.unwrap_or(p.device).resolve()?;
    #[cfg(feature = "torch")]
    let device = p.device.device()?;
    p.inputs.verify(&config, |bytes| {
        opts.check_interrupt()?;
        if opts.verbose && bytes.is_multiple_of(2048 * 1024 * 1024) {
            eprintln!("checking input fingerprint  {} MiB", bytes / (1024 * 1024));
        }
        Ok(())
    })?;
    opts.check_interrupt()?;
    let opt = saved.optimizer.context("missing optimizer moments")?;
    #[cfg(feature = "torch")]
    let (net, opt) = {
        tch::set_num_threads(p.settings.threads as i32);
        let net = Trainer::load(saved.weights, device, true)?;
        let mut opt = opt;
        for t in opt.first.iter_mut().chain(&mut opt.second) {
            *t = t.f_to_device(device)?;
        }
        (net, opt)
    };
    #[cfg(not(feature = "torch"))]
    let net = Trainer::load(saved.weights, p.settings.threads)?;
    let state = Session {
        profile,
        net,
        opt,
        best: saved.best,
        p,
    };
    let mut run = Run::open(path, lock, false)?;
    run.tuning = tuning;
    run.repair_log_tail()?;
    if recovered {
        run.preserve_previous = true;
        run.checkpoint(&state)?;
    }
    // Repair the derived model if the last process exited between checkpoint and export.
    run.export(&state)?;
    run.log_progress(
        json!({"event":"resume","updates":state.p.updates,"recovered_previous":recovered,
        "device":state.p.device,"epoch_limit":state.p.epoch_limit}),
        state.p.skipped_zero_batches,
    )?;
    let report = state.run(&config, &mut run, &opts, recovered)?;
    Ok((report, run.exported))
}
