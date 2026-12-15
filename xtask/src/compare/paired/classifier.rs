//! Common one-thread classifier fits for the section and repeat-purchase
//! protocols. Keep dataset construction, controls and scoring in each study.
use super::{Run, digest, invoke, tree_config, valid_hash};
use crate::compare::atlas::{Timing, worker};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::compare) enum Engine {
    TabRivet,
    XGBoost,
}

pub(in crate::compare) trait Plan: Copy {
    const CLASSES: usize;
    fn engine(self) -> Engine;
    fn seed(self) -> u64;
    fn features(self) -> usize;
    fn folder(self, root: &Path) -> PathBuf;
    fn weight_column(self) -> Option<&'static str> {
        None
    }

    fn model(self, root: &Path) -> PathBuf {
        self.folder(root).join(match self.engine() {
            Engine::TabRivet => "best.safetensors",
            Engine::XGBoost => "trees.ubj",
        })
    }

    fn settings(self) -> Value {
        let mut settings = match self.engine() {
            Engine::TabRivet => {
                json!({"batch_size":512, "shuffle_batches":16, "checkpoint_steps":1000,
                "device":"cpu", "epochs":16, "learning_rate":0.003, "patience":3,
                "threads":1, "weight_decay":0.01})
            }
            Engine::XGBoost => tree_config(Self::CLASSES),
        };
        settings["seed"] = json!(self.seed());
        if let Some(name) = self.weight_column() {
            settings["weight_column"] = json!(name);
        }
        settings
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Fit<C, E> {
    pub case: C,
    pub settings: Value,
    pub process: Timing,
    pub selected: usize,
    pub validation_loss: Vec<f64>,
    pub model_bytes: u64,
    pub model_sha256: String,
    pub content_sha256: Option<String>,
    pub exports: BTreeMap<String, E>,
}

impl<C: Plan, E> Fit<C, E> {
    pub(super) fn check_selection(&self, local: Option<&Path>) -> Result<()> {
        self.process.check()?;
        let native = self.case.engine() == Engine::TabRivet;
        let (max, patience) = if native { (16, 3) } else { (2000, 50) };
        ensure!(
            self.model_bytes > 0
                && valid_hash(&self.model_sha256)
                && self.content_sha256.is_some() == native
                && self.content_sha256.as_deref().is_none_or(valid_hash)
                && self.settings == self.case.settings()
                && (1..=max).contains(&self.validation_loss.len()),
            "changed model or settings"
        );
        let mut best = 0;
        for (i, &loss) in self.validation_loss.iter().enumerate() {
            ensure!(loss.is_finite() && loss >= 0. && i - best <= patience);
            if loss < self.validation_loss[best] {
                best = i;
            }
        }
        ensure!(
            self.selected == best + 1
                && self.validation_loss.len() == max.min(self.selected + patience),
            "selection or patience mismatch"
        );
        if let Some(dir) = local {
            let model = self.case.model(dir);
            ensure!(
                model.metadata()?.len() == self.model_bytes && digest(&model)? == self.model_sha256
            );
        }
        Ok(())
    }

    pub(super) fn check_loss(&self, loss: f64) -> Result<()> {
        let tol = if self.case.engine() == Engine::TabRivet {
            1e-10
        } else {
            2e-6
        };
        let selected = self.validation_loss[self.selected - 1];
        ensure!(
            (loss - selected).abs() < tol,
            "exported validation loss {loss} differs from selected {selected}"
        );
        Ok(())
    }

    pub(super) fn native(
        run: &Run,
        root: &Path,
        case: C,
        yaml: &Path,
        check: &Value,
    ) -> Result<Self> {
        ensure!(case.engine() == Engine::TabRivet);
        let dir = case.folder(root);
        let cli = &run.cli;
        let (process, report) = worker(
            cli.command()
                .arg("train")
                .arg(yaml)
                .arg("--run")
                .arg(&dir)
                .args(["--quiet", "--device", "cpu"]),
        )?;
        let model = case.model(root);
        let selected = invoke(cli.command().arg("inspect").arg(&model))?;
        let checkpoint = invoke(
            cli.command()
                .arg("inspect")
                .arg(dir.join("latest.safetensors")),
        )?;
        let p = &checkpoint["progress"];
        ensure!(
            selected["profile"] == check["profile"]
                && selected["progress"].is_null()
                && checkpoint["profile"] == check["profile"]
                && p["settings"] == case.settings()
                && p["best"] == report["best"]
                && p["last"] == report["last"]
                && p["inputs"] == check["inputs"]
                && p["device"] == "cpu"
                && report.get("skipped_zero_batches").is_none(),
            "unexpected native checkpoint"
        );
        let mut losses = Vec::new();
        let mut best = f64::INFINITY;
        let batches = check["inputs"]["train"]["rows"]
            .as_u64()
            .context("training rows")?
            .div_ceil(512);
        for line in fs::read_to_string(dir.join("metrics.jsonl"))?.lines() {
            let event: Value = serde_json::from_str(line)?;
            if event["event"] == "epoch" {
                let loss = event["validation"]["log_loss"]
                    .as_f64()
                    .context("missing log loss")?;
                losses.push(loss);
                ensure!(
                    event["epoch"] == losses.len()
                        && event["updates"] == losses.len() as u64 * batches
                        && event["improved"] == (loss < best)
                        && event["validation"]["rows"] == check["inputs"]["validation"]["rows"]
                );
                best = best.min(loss);
            }
        }
        ensure!(
            p["completed_epochs"] == losses.len()
                && p["updates"] == batches * losses.len() as u64
                && p["best"]["metrics"]["log_loss"] == best
        );
        Ok(Self {
            case,
            process,
            settings: p["settings"].clone(),
            selected: serde_json::from_value(p["best"]["epoch"].clone())?,
            validation_loss: losses,
            model_bytes: model.metadata()?.len(),
            model_sha256: digest(&model)?,
            content_sha256: Some(serde_json::from_value(selected["content_sha256"].clone())?),
            exports: BTreeMap::new(),
        })
    }

    pub(super) fn trees(run: &Run, root: &Path, case: C, data: &Path) -> Result<Self> {
        ensure!(case.engine() == Engine::XGBoost);
        let mut cmd = run.tree.as_ref().context("missing XGBoost")?.command();
        let model = case.model(root);
        fs::create_dir(case.folder(root))?;
        cmd.arg("fit")
            .arg(data)
            .args([
                case.features().to_string(),
                C::CLASSES.to_string(),
                case.seed().to_string(),
            ])
            .arg("--save-only")
            .arg(&model);
        if let Some(column) = case.weight_column() {
            cmd.arg("--weights").arg(data.join(format!("{column}.f32")));
        }
        let (process, mut report) = worker(&cmd)?;
        Ok(Self {
            case,
            process,
            settings: case.settings(),
            selected: serde_json::from_value(report["selected"].take())?,
            validation_loss: serde_json::from_value(report["validation_loss"].take())?,
            model_bytes: model.metadata()?.len(),
            model_sha256: digest(&model)?,
            content_sha256: None,
            exports: BTreeMap::new(),
        })
    }

    pub(super) fn predict(
        &self,
        run: &Run,
        root: &Path,
        input: &Path,
        output: &Path,
        rows: usize,
    ) -> Result<Timing> {
        let model = self.case.model(root);
        ensure!(digest(&model)? == self.model_sha256);
        let (process, report) = match self.case.engine() {
            Engine::TabRivet => worker(
                run.cli
                    .command()
                    .arg("predict")
                    .arg(model)
                    .arg(input)
                    .args(["--threads", "1", "--batch-size", "512", "-o"])
                    .arg(output),
            )?,
            Engine::XGBoost => worker(
                run.tree
                    .as_ref()
                    .context("missing XGBoost")?
                    .command()
                    .arg("predict")
                    .arg(model)
                    .arg(input)
                    .args([self.case.features().to_string(), C::CLASSES.to_string()])
                    .arg(output),
            )?,
        };
        if let Some(id) = &self.content_sha256 {
            ensure!(report["model_content_sha256"] == *id && report["threads"] == 1);
        }
        ensure!(report["rows"] == rows);
        Ok(process)
    }
}
