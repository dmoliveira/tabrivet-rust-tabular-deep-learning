//! A fresh validation comparison: changing block length changes training order.
use super::{CASES, Case, digest, id, invoke, read_json, valid_hash};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{path::Path, process::Command};

const GRID: &str = "examples/msnbc/shuffle.yaml";
const BLOCKS: [usize; 3] = [16, 256, 337];
const SEEDS: [u64; 3] = [42, 7, 123];

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Fit {
    pub seed: u64,
    pub epoch: u64,
    pub loss: f64,
    pub accuracy: f64,
    model_content_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Trial {
    pub blocks: usize,
    pub bytes: usize,
    pub fits: Vec<Fit>,
    pub mean: f64,
    pub stddev: f64,
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Grid {
    grid_sha256: String,
    pub trials: Vec<Trial>,
    pub selected: usize,
    pub peak_rss_bytes: Option<u64>,
}

impl Grid {
    pub(super) fn check(&self, cases: &[Case]) -> Result<()> {
        ensure!(self.grid_sha256 == digest(Path::new(GRID))? && self.peak_rss_bytes != Some(0));
        ensure!(self.trials.len() == BLOCKS.len());
        for (i, (t, blocks)) in self.trials.iter().zip(BLOCKS).enumerate() {
            ensure!(
                t.blocks == blocks && t.bytes == 34 * 512 * blocks && t.fits.len() == SEEDS.len()
            );
            for (fit, seed) in t.fits.iter().zip(SEEDS) {
                ensure!(
                    fit.seed == seed
                        && valid_hash(&fit.model_content_sha256)
                        && (1..=16).contains(&fit.epoch)
                        && fit.loss >= 0.
                        && (0.0..=1.).contains(&fit.accuracy)
                );
            }
            let mean = t.fits.iter().map(|f| f.loss).sum::<f64>() / 3.;
            let variance = t.fits.iter().map(|f| (f.loss - mean).powi(2)).sum::<f64>() / 3.;
            ensure!(mean == t.mean && (variance.sqrt() - t.stddev).abs() <= 1e-14);
            // Seed 42 must match the two independently timed configurations.
            if i < 2 {
                let fit = &t.fits[0];
                let case = &cases[i];
                ensure!(
                    case.samples[0].identity.model_content_sha256 == fit.model_content_sha256
                        && case.best["epoch"] == fit.epoch
                        && case.best["metrics"]["log_loss"] == fit.loss
                        && case.best["metrics"]["accuracy"] == fit.accuracy
                );
            }
        }
        let best = self
            .trials
            .iter()
            .min_by(|a, b| a.mean.total_cmp(&b.mean))
            .context("empty search")?;
        ensure!(self.selected == best.blocks);
        Ok(())
    }
}

pub(super) fn measure(dir: &Path, cli: &Path, search: Option<&Path>) -> Result<Grid> {
    let path = search.map_or_else(|| dir.join("search"), Path::to_owned);
    if search.is_none() {
        invoke(
            Command::new(cli)
                .args(["tune", "examples/msnbc/next.yaml", "--grid", GRID, "--run"])
                .arg(&path),
        )?;
    }
    let report = read_json(&path.join("report.json"))?;
    let [_, train, validation] = CASES[0].hashes()?;
    let board = report["leaderboard"].as_array().context("no trials")?;
    ensure!(
        board.len() == BLOCKS.len()
            && report["metric"] == "log_loss"
            && report["inputs"]["train"]["sha256"] == train
            && report["inputs"]["validation"]["sha256"] == validation
            && report["selected_model"] == board[0]["runs"][0]["model"]
    );
    let mut trials = vec![];
    let mut base = board[0]["training"].clone();
    let selected = base["shuffle_batches"]
        .as_u64()
        .context("missing block count")? as usize;
    for (i, blocks) in BLOCKS.into_iter().enumerate() {
        let t = board
            .iter()
            .find(|t| t["number"] == i + 1)
            .context("missing trial")?;
        base["shuffle_batches"] = Value::from(blocks);
        ensure!(
            t["training"] == base
                && base["batch_size"] == 512
                && base["seed"] == SEEDS[0]
                && t["runs"]
                    .as_array()
                    .is_some_and(|runs| runs.len() == SEEDS.len())
        );
        let mut fits = vec![];
        for (j, seed) in SEEDS.into_iter().enumerate() {
            let run = &t["runs"][j];
            let folder = path.join(format!("trial-{:03}/seed-{seed}", i + 1));
            let model = folder.join("best.safetensors");
            let inspect = |p: &Path| invoke(Command::new(cli).arg("inspect").arg(p));
            let latest = inspect(&folder.join("latest.safetensors"))?;
            let progress = &latest["progress"];
            let mut settings = base.clone();
            settings["seed"] = seed.into();
            let scores = invoke(Command::new(cli).arg("evaluate").arg(&model).args([
                "examples/msnbc/validation.csv",
                "--batch-size",
                "512",
            ]))?;
            ensure!(
                progress["settings"] == settings
                    && progress["inputs"] == report["inputs"]
                    && progress["best"]["metrics"] == scores
                    && scores == run["metrics"]
                    && progress["best"]["epoch"] == run["best_epoch"]
                    && run["score"] == scores["log_loss"]
                    && run["seed"] == seed
                    && scores["rows"] == 37_053,
                "grid fit disagrees: {blocks}, seed {seed}"
            );
            fits.push(Fit {
                seed,
                epoch: run["best_epoch"].as_u64().context("missing epoch")?,
                loss: scores["log_loss"].as_f64().context("missing loss")?,
                accuracy: scores["accuracy"].as_f64().context("missing accuracy")?,
                model_content_sha256: id(&inspect(&model)?)?,
            });
        }
        trials.push(Trial {
            blocks,
            fits,
            bytes: t["buffers"]["shuffle_bytes"]
                .as_u64()
                .context("missing budget")? as usize,
            mean: t["mean_score"].as_f64().context("missing mean")?,
            stddev: t["stddev"].as_f64().context("missing spread")?,
        });
    }
    Ok(Grid {
        grid_sha256: digest(Path::new(GRID))?,
        trials,
        selected,
        peak_rss_bytes: report["peak_rss_bytes"].as_u64(),
    })
}
