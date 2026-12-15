//! Checkpoint, prediction and metric identity for paired release trainers.
use super::{digest, invoke, trials, valid_hash};
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Identity {
    pub model_content_sha256: String,
    checkpoint_content_sha256: String,
    validation_csv_sha256: String,
    epochs_sha256: String,
}

impl Identity {
    pub fn check(&self) -> Result<()> {
        for hash in [
            &self.model_content_sha256,
            &self.checkpoint_content_sha256,
            &self.validation_csv_sha256,
            &self.epochs_sha256,
        ] {
            ensure!(valid_hash(hash), "invalid fit identity");
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Sample {
    #[serde(flatten)]
    trial: trials::Trial,
    fit_seconds: f64,
    fit_peak_bytes: Option<u64>,
    pub identity: Identity,
}

impl Sample {
    pub fn new(round: usize, side: &str, job: &Value, identity: Identity) -> Result<Self> {
        Ok(Self {
            trial: trials::Trial::new(round, side, job)?,
            fit_seconds: job["result"]["elapsed_seconds"]
                .as_f64()
                .context("missing fit time")?,
            fit_peak_bytes: job["result"]["peak_rss_bytes"].as_u64(),
            identity,
        })
    }
}

pub(super) fn compare(samples: &[Sample]) -> Result<trials::Comparison> {
    let stats = trials::compare(samples.iter().map(|s| (&s.trial, s.fit_seconds)))?;
    let first = &samples[0].identity;
    first.check()?;
    ensure!(
        samples
            .iter()
            .all(|s| s.identity == *first && s.fit_peak_bytes != Some(0)),
        "training outcome changed"
    );
    Ok(stats)
}

pub(super) fn id(artifact: &Value) -> Result<String> {
    Ok(artifact["content_sha256"]
        .as_str()
        .context("missing content hash")?
        .into())
}

// Keep all epochs, removing only runtime and RAM readings.
fn epochs(path: &Path) -> Result<Vec<Value>> {
    let mut rows = vec![];
    for line in fs::read_to_string(path.join("metrics.jsonl"))?.lines() {
        let mut row: Value = serde_json::from_str(line)?;
        if row["event"] == "epoch" {
            let event = row.as_object_mut().context("invalid epoch")?;
            event.remove("elapsed_seconds");
            event.remove("peak_rss_bytes");
            ensure!(event["epoch"] == rows.len() + 1);
            rows.push(row);
        }
    }
    Ok(rows)
}

pub(super) struct Checked {
    pub settings: Value,
    pub profile: Value,
    pub identity: Identity,
}

/// Inspect, hash and export outside the timed training process.
pub(super) fn inspect(cli: &Path, run: &Path, input: &Path, fit: &Value) -> Result<Checked> {
    let inspect = |file: &str| invoke(Command::new(cli).arg("inspect").arg(run.join(file)));
    let model = inspect("best.safetensors")?;
    let latest = inspect("latest.safetensors")?;
    let progress = &latest["progress"];
    let log = epochs(run)?;
    ensure!(
        fit["device"] == "cpu"
            && fit["rows_in_epoch"] == 0
            && fit["completed_epochs"] == log.len()
            && log.last().is_some_and(|e| e["validation"] == fit["last"])
            && model["profile"] == latest["profile"]
            && progress["best"] == fit["best"]
            && progress["inputs"] == fit["inputs"]
            && progress["updates"] == fit["updates"],
        "inconsistent fit in {}",
        run.display()
    );
    let csv = run.join("validation.csv");
    let export = invoke(
        Command::new(cli)
            .arg("predict")
            .arg(run.join("best.safetensors"))
            .arg(input.join("validation.csv"))
            .arg("-o")
            .arg(&csv),
    )?;
    ensure!(
        export["rows"] == fit["inputs"]["validation"]["rows"]
            && export["model_content_sha256"] == model["content_sha256"]
    );
    Ok(Checked {
        settings: progress["settings"].clone(),
        profile: model["profile"].clone(),
        identity: Identity {
            model_content_sha256: id(&model)?,
            checkpoint_content_sha256: id(&latest)?,
            validation_csv_sha256: digest(&csv)?,
            epochs_sha256: sha256(serde_json::to_vec(&log)?.as_slice())?,
        },
    })
}
