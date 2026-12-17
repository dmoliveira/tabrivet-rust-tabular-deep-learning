//! CPU fits with strict early stopping and independent CSV exports.
//! Keep dataset construction, controls and held-out scoring in each study.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(in crate::compare) enum Engine {
    TabRivet,
    XGBoost,
}

#[derive(Clone, Copy)]
pub(in crate::compare) enum Objective {
    Regression,
    Classification(usize),
    Ranking,
}

impl Objective {
    pub(super) fn classes(self) -> Option<usize> {
        match self {
            Self::Regression => Some(0),
            Self::Classification(n) => Some(n),
            Self::Ranking => None,
        }
    }

    fn loss(self, metrics: &Value) -> Result<f64> {
        Ok(match self {
            Self::Regression => metrics["rmse"].as_f64().context("missing RMSE")?,
            Self::Classification(_) => metrics["log_loss"].as_f64().context("missing log loss")?,
            Self::Ranking => 1. - metrics["ndcg_at_10"].as_f64().context("missing NDCG")?,
        })
    }

    fn tree_settings(self) -> Value {
        match self.classes() {
            Some(n) => tree_config(n),
            None => json!({"version":"3.4.1","booster":"gbtree","tree_method":"hist",
                "device":"cpu","objective":"rank:ndcg","ndcg_exp_gain":1,"nthread":1,"eta":0.05,
                "selection":"1 - stable NDCG@10","max_rounds":500,"patience":25}),
        }
    }
}

pub(in crate::compare) trait Plan: Copy {
    fn objective(self) -> Objective;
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

    fn native_settings(self) -> Value {
        json!({"batch_size":512, "shuffle_batches":16, "checkpoint_steps":1000,
                "device":"cpu", "epochs":16, "learning_rate":0.003, "patience":3,
                "threads":1, "weight_decay":0.01})
    }

    fn settings(self) -> Value {
        let mut settings = match self.engine() {
            Engine::TabRivet => self.native_settings(),
            Engine::XGBoost => self.objective().tree_settings(),
        };
        settings["seed"] = json!(self.seed());
        if let Some(name) = self.weight_column() {
            settings["weight_column"] = json!(name);
        }
        settings
    }

    /// Replay strict improvement and the stopping boundary, including
    /// the final non-improving epochs after the selected checkpoint.
    fn check_epochs(self, selected: usize, losses: &[f64]) -> Result<()> {
        let settings = self.settings();
        let limit = if self.engine() == Engine::TabRivet {
            "epochs"
        } else {
            "max_rounds"
        };
        let max: usize = serde_json::from_value(settings[limit].clone())?;
        let patience: usize = serde_json::from_value(settings["patience"].clone())?;
        ensure!((1..=max).contains(&losses.len()), "invalid epoch count");
        let mut best = 0;
        for (i, &loss) in losses.iter().enumerate() {
            ensure!(loss.is_finite() && loss >= 0. && i - best <= patience);
            if matches!(self.objective(), Objective::Ranking) {
                ensure!(loss <= 1., "invalid ranking loss");
            }
            if loss < losses[best] {
                best = i;
            }
        }
        ensure!(
            selected == best + 1 && losses.len() == max.min(selected + patience),
            "selection or patience mismatch"
        );
        Ok(())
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
        ensure!(
            self.model_bytes > 0
                && valid_hash(&self.model_sha256)
                && self.content_sha256.is_some() == native
                && self.content_sha256.as_deref().is_none_or(valid_hash)
                && self.settings == self.case.settings(),
            "changed model or settings"
        );
        self.case
            .check_epochs(self.selected, &self.validation_loss)?;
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

    /// Re-read the original epoch records, including epochs that didn't
    /// improve. Checking the selected model alone cannot validate those.
    pub(super) fn history(case: C, dir: &Path, updates: u64, rows: u64) -> Result<Vec<f64>> {
        let log = fs::read_to_string(dir.join("metrics.jsonl"))?;
        Self::epoch_losses(case, log.lines(), updates, rows)
    }

    pub(super) fn epoch_losses<'a>(
        case: C,
        lines: impl Iterator<Item = &'a str>,
        updates: u64,
        rows: u64,
    ) -> Result<Vec<f64>> {
        let mut losses = Vec::new();
        let mut best = f64::INFINITY;
        for line in lines {
            let event: Value = serde_json::from_str(line)?;
            if event["event"] == "epoch" {
                let loss = case.objective().loss(&event["validation"])?;
                losses.push(loss);
                ensure!(
                    event["epoch"] == losses.len()
                        && event["updates"] == losses.len() as u64 * updates
                        && event["improved"] == (loss < best)
                        && event["validation"]["rows"] == rows
                );
                best = best.min(loss);
            }
        }
        Ok(losses)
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
        let train = &check["inputs"]["train"];
        let batches = match case.objective() {
            Objective::Regression | Objective::Classification(_) => train["rows"]
                .as_u64()
                .context("training rows")?
                .div_ceil(p["settings"]["batch_size"].as_u64().context("batch size")?),
            Objective::Ranking => train["groups"].as_u64().context("training queries")?,
        };
        let rows = check["inputs"]["validation"]["rows"]
            .as_u64()
            .context("validation rows")?;
        let losses = Self::history(case, &dir, batches, rows)?;
        let best = losses.iter().copied().fold(f64::INFINITY, f64::min);
        ensure!(
            p["completed_epochs"] == losses.len()
                && p["updates"] == batches * losses.len() as u64
                && case.objective().loss(&p["best"]["metrics"])? == best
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
        match case.objective().classes() {
            Some(n) => {
                cmd.arg("fit")
                    .arg(data)
                    .args([
                        case.features().to_string(),
                        n.to_string(),
                        case.seed().to_string(),
                    ])
                    .arg("--save-only");
            }
            None => {
                cmd.arg("rank-fit")
                    .arg(data)
                    .args([case.features().to_string(), case.seed().to_string()]);
            }
        }
        cmd.arg(&model);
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
            Engine::XGBoost => {
                let mut cmd = run.tree.as_ref().context("missing XGBoost")?.command();
                let classes = self.case.objective().classes();
                cmd.arg(if classes.is_some() {
                    "predict"
                } else {
                    "rank-predict"
                })
                .arg(model)
                .arg(input)
                .arg(self.case.features().to_string());
                if let Some(n) = classes {
                    cmd.arg(n.to_string());
                }
                worker(cmd.arg(output))?
            }
        };
        if let Some(id) = &self.content_sha256 {
            ensure!(report["model_content_sha256"] == *id && report["threads"] == 1);
        }
        ensure!(report["rows"] == rows);
        Ok(process)
    }
}
