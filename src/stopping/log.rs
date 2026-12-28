//! Read the trainer's event stream without opening data or checkpoint files.
use crate::{Config, Metrics, config::StoppingPreview, data::Inputs, storage};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, ErrorKind, Read},
    path::Path,
};

pub(super) fn lock(run: &Path) -> Result<Option<storage::Lock>> {
    let file = match File::open(run.join("run.lock")) {
        Ok(file) => file,
        // A detached copy needs only the config and log.
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    Ok(Some(storage::Lock::shared(file).context(
        "run already in use or filesystem locking unavailable",
    )?))
}

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event {
    Start {
        seed: u64,
        inputs: Inputs,
    },
    Epoch {
        epoch: u32,
        updates: u64,
        validation: Metrics,
        roc_auc: Option<f64>,
        improved: bool,
    },
    Checkpoint {
        epoch: u32,
    },
    Stop {
        epoch: u32,
        status: String,
    },
    Resume {
        epoch_limit: u32,
        updates: u64,
    },
    LogRepaired,
}

pub(super) struct History {
    pub inputs: Inputs,
    pub epochs: u32,
    pub limit: u32,
    pub sha256: String,
}

// Bound the buffer even for an unterminated line. The trainer uses the
// same 8 KiB bound when repairing a partial event on resume.
struct Events {
    reader: BufReader<File>,
    line: Vec<u8>,
    digest: Sha256,
    number: u64,
}

impl Events {
    fn open(path: &Path) -> Result<Self> {
        ensure!(
            fs::symlink_metadata(path)?.is_file(),
            "expected a regular metrics log"
        );
        Ok(Self {
            reader: BufReader::new(File::open(path)?),
            line: Vec::new(),
            digest: Sha256::new(),
            number: 0,
        })
    }

    fn next(&mut self) -> Result<Option<Event>> {
        self.line.clear();
        let n = self
            .reader
            .by_ref()
            .take(8193)
            .read_until(b'\n', &mut self.line)?;
        if n == 0 {
            return Ok(None);
        }
        self.number += 1;
        ensure!(
            n <= 8192,
            "metrics.jsonl:{}: event exceeds 8 KiB",
            self.number
        );
        self.digest.update(&self.line);
        let event = serde_json::from_slice(&self.line)
            .with_context(|| format!("metrics.jsonl:{}: invalid training event", self.number))?;
        Ok(Some(event))
    }
}

pub(super) fn read(
    run: &Path,
    config: &Config,
    mut visit: impl FnMut(u32, &Metrics, Option<f64>),
) -> Result<History> {
    let mut events = Events::open(&run.join("metrics.jsonl")).context("opening metrics.jsonl")?;
    let Some(Event::Start { seed, inputs }) = events.next()? else {
        bail!("expected start at metrics.jsonl:1");
    };
    ensure!(
        seed == config.training.seed,
        "seed differs from config.toml"
    );
    let mut limit = config.training.epochs;
    inputs.validate_record(config.schema.task, limit)?;
    let rule = config.training.stopping_rule();
    let mut recorded = StoppingPreview::EMPTY;
    let mut last_epoch_update = 0;
    let mut stopped = false;
    while let Some(event) = events.next()? {
        let number = events.number;
        let completed = recorded.completed_epochs;
        let active = !stopped && !recorded.early_stopped && completed < limit;
        match event {
            Event::Start { .. } => bail!("metrics.jsonl:{number}: repeated start"),
            Event::LogRepaired => (),
            Event::Checkpoint { epoch } => ensure!(
                active && epoch == completed + 1,
                "metrics.jsonl:{number}: unexpected checkpoint at epoch {epoch}"
            ),
            Event::Epoch {
                epoch,
                updates,
                validation,
                roc_auc,
                improved,
            } => {
                ensure!(
                    active && epoch == completed + 1 && updates > last_epoch_update,
                    "metrics.jsonl:{number}: expected consecutive epochs and increasing updates"
                );
                validation
                    .validate_record(&config.schema, &inputs.validation)
                    .with_context(|| format!("metrics.jsonl:{number}: epoch {epoch}"))?;
                config.training.selection_metric.check(roc_auc)?;
                let loss = roc_auc.map_or_else(|| validation.score(), |a| 1. - a);
                ensure!(
                    recorded.observe(rule, loss) == improved,
                    "metrics.jsonl:{number}: recorded improvement disagrees at epoch {epoch}"
                );
                last_epoch_update = updates;
                visit(epoch, &validation, roc_auc);
            }
            Event::Stop { epoch, status } => {
                let expected = if recorded.early_stopped {
                    "early_stopped"
                } else if completed == limit {
                    "completed"
                } else {
                    "paused"
                };
                ensure!(
                    !stopped && epoch == completed && status == expected,
                    "metrics.jsonl:{number}: inconsistent stop at epoch {epoch}"
                );
                stopped = true;
            }
            Event::Resume {
                epoch_limit,
                updates,
            } => {
                if updates < last_epoch_update {
                    bail!("metrics.jsonl:{number}: resume rolls back a logged epoch");
                }
                ensure!(
                    (limit..=1_000_000).contains(&epoch_limit),
                    "metrics.jsonl:{number}: invalid resumed epoch limit"
                );
                inputs.validate_record(config.schema.task, epoch_limit)?;
                limit = epoch_limit;
                stopped = false;
            }
        }
    }
    Ok(History {
        inputs,
        epochs: recorded.completed_epochs,
        limit,
        sha256: hex::encode(events.digest.finalize()),
    })
}

#[cfg(all(test, unix))]
#[test]
fn preview_lock_releases_with_a_duplicate_open() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("run.lock");
    File::create(&path)?;
    let first = lock(temp.path())?.expect("run.lock exists");
    let inherited = first.duplicate_for_test()?;
    let other = lock(temp.path())?.expect("run.lock exists");
    let writer = File::options().read(true).write(true).open(&path)?;
    assert!(writer.try_lock().is_err());
    drop(first);
    assert!(writer.try_lock().is_err());
    drop(other);
    writer.try_lock()?;
    drop(inherited);
    assert!(lock(temp.path()).is_err());
    writer.unlock()?;
    Ok(())
}
