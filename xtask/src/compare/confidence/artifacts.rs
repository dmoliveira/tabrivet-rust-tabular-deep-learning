//! Evidence retained by a local run, beyond the portable study.
use super::{Calibration, Model, REPLAYS, Report, SEEDS, Study, TASKS, digest, measure};
use crate::compare::invoke;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn read(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path).with_context(|| path.display().to_string())?)
        .with_context(|| path.display().to_string())
}

pub(super) fn recipe(data: &Path, seed: u64) -> Result<String> {
    let text = fs::read_to_string(data.join("classifier.yaml"))?;
    ensure!(text.matches("seed: 42").count() == 1, "unexpected recipe");
    Ok(text.replace("seed: 42", &format!("seed: {seed}")))
}

pub(super) fn replay(bytes: &[u8], times: usize) -> Result<impl Iterator<Item = &[u8]>> {
    let start = bytes
        .iter()
        .position(|&b| b == b'\n')
        .context("missing header")?
        + 1;
    ensure!(bytes.ends_with(b"\n"), "expected complete records");
    Ok(std::iter::once(&bytes[..start]).chain(std::iter::repeat_n(&bytes[start..], times)))
}

pub(super) fn sidecar(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("temperature-{index}.json"))
}

impl Calibration {
    fn verify(&self, dir: &Path, repeats: usize, model: &str, split: &str) -> Result<()> {
        let first = repeats * self.samples.len();
        for i in first..first + self.samples.len() {
            let path = sidecar(dir, i);
            ensure!(
                digest(&path)? == self.sidecar_sha256,
                "changed {}",
                path.display()
            );
        }
        // Rebuild the signed fields in wire order, independently of JSON map
        // ordering. All trials had the same file digest, so decode just one.
        #[derive(serde::Serialize)]
        struct Parameters<'a> {
            version: u32,
            model_sha256: &'a str,
            calibration_sha256: &'a str,
            rows: usize,
            temperature: f64,
        }
        let parameters = Parameters {
            version: 1,
            model_sha256: model,
            calibration_sha256: split,
            rows: self.rows,
            temperature: self.temperature,
        };
        let mut hash = Sha256::new();
        hash.update(b"tabrivet-temperature-v1\0");
        hash.update(serde_json::to_vec(&parameters)?);
        let path = sidecar(dir, first);
        ensure!(
            read(&path)?
                == json!({"parameters": parameters, "sha256": hex::encode(hash.finalize())}),
            "wrong model, split, fit or checksum in {}",
            path.display()
        );
        Ok(())
    }
}

pub(super) fn scores(
    dir: &Path,
    previous: bool,
    temperature: f64,
    primary: bool,
) -> Result<(Report, Report, Option<Vec<f64>>)> {
    let score = |method: &str| -> Result<Value> {
        let mut report = read(&dir.join(format!("{method}.json")))?;
        let rows = report["rows"].as_u64().context("missing test rows")?;
        let ranks = report["top_k_accuracy"]
            .as_array()
            .context("missing class ranks")?;
        ensure!(
            report["kind"] == "classification" && ranks.last().is_some_and(|r| r["hits"] == rows),
            "invalid {method}.json test count"
        );
        for (i, rank) in ranks.iter().enumerate() {
            let hits = rank["hits"].as_u64().context("missing hits")?;
            ensure!(
                rank["k"] == i + 1 && rank["accuracy"] == hits as f64 / rows as f64,
                "invalid {method}.json top-{} accuracy",
                i + 1
            );
        }
        report["hits"] = ranks.iter().map(|row| row["hits"].clone()).collect();
        report["ranked_csv_sha256"] = digest(&dir.join(format!("{method}.csv")))?.into();
        Ok(report)
    };
    let before = score("original")?;
    let after = score("scaled")?;
    if previous {
        ensure!(
            before == score("previous")?,
            "previous.csv or previous.json differs from original"
        );
    }
    for field in [
        "confusion_matrix",
        "per_class",
        "top_k_accuracy",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "roc_auc",
        "average_precision",
    ] {
        ensure!(
            before.get(field).is_some() && before[field] == after[field],
            "missing or changed {field} after calibration"
        );
    }
    let original = serde_json::from_value(before).context("original.json")?;
    let scaled = serde_json::from_value(after).context("scaled.json")?;
    let example = measure::compare(
        &dir.join("original.csv"),
        &dir.join("scaled.csv"),
        &original,
        temperature,
        primary,
    )?;
    Ok((original, scaled, example))
}

impl Model {
    fn training(&self, dir: &Path, bin: &Path, inputs: &Value) -> Result<()> {
        let inspect = |file: &str| invoke(Command::new(bin).arg("inspect").arg(dir.join(file)));
        let best = inspect("best.safetensors")?;
        ensure!(
            best["content_sha256"] == self.content_sha256,
            "changed best.safetensors"
        );
        let latest = inspect("latest.safetensors")?;
        let progress = &latest["progress"];
        // The trainer's rollback checkpoint is independent of the optional control CLI.
        let backup = inspect("previous.safetensors")?;
        ensure!(
            backup["profile"] == latest["profile"]
                && backup["progress"]["settings"] == progress["settings"]
                && backup["progress"]["inputs"] == *inputs,
            "previous.safetensors is from a different training run"
        );
        let train = read(&dir.join("training.json"))?;
        ensure!(
            latest["profile"] == best["profile"]
                && progress["settings"]["seed"] == self.seed
                && train["inputs"] == *inputs
                && train["best"]["epoch"] == self.epoch
                && train["device"] == "cpu"
                && train["rows_in_epoch"] == 0
                && train["recovered_previous"] == false
                && matches!(
                    train["status"].as_str(),
                    Some("completed" | "early_stopped")
                ),
            "training.json inputs, selected epoch or settings disagree with study"
        );
        for field in [
            "inputs",
            "device",
            "completed_epochs",
            "updates",
            "best",
            "last",
        ] {
            ensure!(
                train[field] == progress[field],
                "training.json {field} disagrees with latest.safetensors"
            );
        }
        // A copied run can have a different root. Don't follow recorded absolute paths.
        let path = |v: &Value| -> Result<String> {
            Ok(v.as_str()
                .context("missing recorded path")?
                .replace('\\', "/"))
        };
        let model = path(&train["best_model"])?;
        let saved = model
            .strip_suffix("/best.safetensors")
            .context("missing training run path")?;
        let dataset = saved
            .strip_suffix(&format!("/{}", self.seed))
            .context("wrong seed path")?;
        ensure!(
            path(&train["checkpoint"])? == format!("{saved}/latest.safetensors")
                && Path::new(dataset).file_name() == dir.parent().and_then(Path::file_name),
            "wrong training.json model or checkpoint path"
        );
        let config: Value = toml::from_str(&fs::read_to_string(dir.join("config.toml"))?)
            .context("invalid resolved config.toml")?;
        let mut schema = best["profile"]["schema"].clone();
        // TOML omits the absent class count on a binary schema.
        if let Some(object) = schema.as_object_mut() {
            object.retain(|_, v| !v.is_null());
        }
        ensure!(
            config["version"] == 1
                && config["training"] == progress["settings"]
                && config["model"] == best["profile"]["model"]
                && config["schema"] == schema
                && path(&config["data"]["train"])? == format!("{dataset}/train.csv")
                && path(&config["data"]["validation"])? == format!("{dataset}/validation.csv"),
            "config.toml disagrees with the training checkpoint"
        );
        self.log(dir, &train, &config)
    }

    fn log(&self, dir: &Path, train: &Value, config: &Value) -> Result<()> {
        let log = fs::read_to_string(dir.join("metrics.jsonl")).context("metrics.jsonl")?;
        let events = log
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()?;
        let [start, records @ .., stop] = events.as_slice() else {
            anyhow::bail!("truncated metrics.jsonl")
        };
        let batch = config["training"]["batch_size"]
            .as_u64()
            .filter(|&v| v > 0)
            .context("invalid batch size")?;
        let rows = train["inputs"]["train"]["rows"]
            .as_u64()
            .context("missing row count")?;
        let steps = rows.div_ceil(batch);
        let interval = config["training"]["checkpoint_steps"]
            .as_u64()
            .filter(|&v| v > 0)
            .context("missing checkpoint interval")?;
        let mut completed = 0_u64;
        let mut updates = 0_u64;
        let mut best_loss = f64::INFINITY;
        let mut selected = None;
        for e in records {
            let epoch = completed + 1;
            let end = epoch * steps;
            let next = updates.saturating_add(interval - updates % interval);
            updates = end.min(next);
            ensure!(
                e["epoch"] == epoch && e["updates"] == updates,
                "wrong training cursor"
            );
            if updates < end {
                ensure!(
                    e["event"] == "checkpoint" && e["rows_in_epoch"] == updates % steps * batch,
                    "invalid checkpoint at step {updates}"
                );
                continue;
            }
            completed = epoch;
            let loss = e["validation"]["log_loss"]
                .as_f64()
                .context("missing validation log loss")?;
            ensure!(
                e["event"] == "epoch"
                    && e["validation"]["rows"] == train["inputs"]["validation"]["rows"]
                    && loss >= 0.
                    && e["improved"] == (loss < best_loss),
                "invalid training log at epoch {epoch}"
            );
            if loss < best_loss {
                best_loss = loss;
                selected = Some(e);
            }
        }
        let selected = selected.context("missing selected epoch")?;
        ensure!(
            start["event"] == "start"
                && start["warm_start"] == false
                && start["seed"] == self.seed
                && start["inputs"] == train["inputs"]
                && train["completed_epochs"] == completed
                && train["rows_this_invocation"] == completed * rows
                && selected["epoch"] == self.epoch
                && selected["validation"] == train["best"]["metrics"]
                && records.last().is_some_and(
                    |e| e["validation"] == train["last"] && e["updates"] == train["updates"]
                )
                && stop["event"] == "stop"
                && stop["epoch"] == train["completed_epochs"]
                && stop["rows_processed"] == train["rows_this_invocation"]
                && ["status", "updates", "elapsed_seconds", "peak_rss_bytes"]
                    .iter()
                    .all(|&k| stop[k] == train[k]),
            "metrics.jsonl disagrees with training.json"
        );
        Ok(())
    }
}

impl Study {
    pub(super) fn verify(&self, root: &Path, bin: &Path) -> Result<()> {
        for (data, (name, _, [train, valid, _, _], _)) in self.datasets.iter().zip(TASKS) {
            let dir = root.join(name);
            let source = Path::new("examples").join(name);
            for (file, hash) in ["train.csv", "validation.csv"]
                .into_iter()
                .zip(&data.inputs[1..])
            {
                ensure!(digest(&dir.join(file))? == *hash, "changed {name}/{file}");
            }
            let inputs = json!({
                "train": {"rows": train, "sha256": data.inputs[1]},
                "validation": {"rows": valid, "sha256": data.inputs[2]}
            });
            for m in &data.models {
                let config = dir.join(format!("classifier-{}.yaml", m.seed));
                ensure!(
                    fs::read_to_string(&config).with_context(|| config.display().to_string())?
                        == recipe(&source, m.seed)?,
                    "changed {}",
                    config.display()
                );
                let run = dir.join(m.seed.to_string());
                m.training(&run, bin, &inputs)
                    .with_context(|| run.display().to_string())?;
                m.calibration
                    .verify(&run, 0, &m.content_sha256, &data.inputs[3])?;
                let (original, scaled, example) = scores(
                    &run,
                    self.previous_sha256.is_some(),
                    m.calibration.temperature,
                    m.seed == SEEDS[0],
                )
                .with_context(|| run.display().to_string())?;
                ensure!(
                    original == m.original,
                    "{}: original.json or original.csv mismatch",
                    run.display()
                );
                ensure!(
                    scaled == m.scaled,
                    "{}: scaled.json or scaled.csv mismatch",
                    run.display()
                );
                ensure!(
                    example == m.example,
                    "{}: saved illustration changed",
                    run.display()
                );
            }
            for (fit, times) in data.replays.iter().zip(REPLAYS) {
                let run = dir.join(SEEDS[0].to_string());
                let path = run.join(format!("replay-{times}.csv"));
                let mut hash = Sha256::new();
                for chunk in replay(&fs::read(source.join("calibration.csv"))?, times)? {
                    hash.update(chunk);
                }
                let split = hex::encode(hash.finalize());
                ensure!(digest(&path)? == split, "changed {}", path.display());
                fit.verify(&run, times, &data.models[0].content_sha256, &split)?;
            }
        }
        Ok(())
    }
}
