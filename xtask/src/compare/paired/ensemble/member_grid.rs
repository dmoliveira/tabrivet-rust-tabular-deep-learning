//! Reconstruct the Cars leaderboard from the six validation exports. The
//! planner compares seed means, not the number of seeds each setting won.
use super::{SEEDS, digest, exports, sha256};
use crate::compare::{calls::builds, fixtures, valid_hash};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, path::Path};

const AUDITED: &str = "59a358c3a9a76c396510116c37aece3d8ed4f8c464e64732f6e643065d88e437";

#[derive(Deserialize)]
struct Study {
    recipe_sha256: String,
    grid_sha256: String,
    report: Report,
}

#[derive(Deserialize)]
struct Report {
    inputs: Value,
    metric: String,
    selected_model: String,
    leaderboard: [Trial; 2],
}

#[derive(Deserialize)]
pub(in crate::compare) struct Trial {
    number: usize,
    model: Value,
    training: Value,
    pub mean_score: f64,
    pub stddev: f64,
    pub runs: [Fit; 3],
}

#[derive(Deserialize)]
pub(in crate::compare) struct Fit {
    pub seed: u64,
    pub best_epoch: usize,
    pub completed_epochs: usize,
    pub score: f64,
    pub elapsed_seconds: f64,
    pub model_bytes: u64,
    validation_csv: String,
    validation_losses: Vec<f64>,
    content_sha256: String,
    model: String,
    pub metrics: Metrics,
}

#[derive(Deserialize)]
pub(in crate::compare) struct Metrics {
    rows: usize,
    log_loss: f64,
    accuracy: f64,
    pub macro_f1: f64,
}

impl Fit {
    pub fn hits(&self) -> u64 {
        (self.metrics.accuracy * self.metrics.rows as f64).round() as u64
    }

    fn check(&self, labels: &[f32], number: usize, seed: u64) -> Result<()> {
        let history = &self.validation_losses;
        let best = history.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1));
        ensure!(
            self.seed == seed
                && self.model == format!("trial-{number:03}/seed-{seed}/best.safetensors")
                && valid_hash(&self.content_sha256)
                && self.model_bytes > 0
                && self.elapsed_seconds > 0.
                && history.len() == self.completed_epochs
                && best.is_some_and(|(i, loss)| i + 1 == self.best_epoch && *loss == self.score)
                && self.completed_epochs == 40.min(self.best_epoch + 6),
            "changed Cars fit or checkpoint selection"
        );
        let values = exports::predictions(self.validation_csv.as_bytes(), labels.len(), 4)?;
        let scores = fixtures::score(labels, &values, 4)?;
        // Use the exported probabilities directly, with the protocol's
        // floor. The general fixture scorer renormalizes before taking logs.
        let mut loss = 0.;
        let (rows, _) = values.as_chunks::<5>();
        for (&y, row) in labels.iter().zip(rows) {
            ensure!((row[1..].iter().sum::<f64>() - 1.).abs() < 1e-12);
            loss -= row[1 + y as usize].max(1e-15).ln();
        }
        ensure!(
            self.metrics.rows == labels.len()
                && scores["accuracy"] == self.metrics.accuracy
                && scores["macro_f1"] == self.metrics.macro_f1
                && self.metrics.log_loss == self.score
                && (loss / labels.len() as f64 - self.score).abs() < 1e-12,
            "Cars validation scores disagree with the predictions"
        );
        Ok(())
    }
}

pub(in crate::compare) fn verified(dir: &Path) -> Result<[Trial; 2]> {
    let study: Study = builds::read_bounded(dir, "cars-members.json.gz", AUDITED, 256 << 10)?;
    let report = study.report;
    let cars = Path::new("examples/cars");
    let validation = fs::read(cars.join("validation.csv"))?;
    let labels = fixtures::labels(&validation, "grade")?;
    ensure!(
        digest(&cars.join("classifier.yaml"))? == study.recipe_sha256
            && digest(&cars.join("members.yaml"))? == study.grid_sha256
            && report.inputs["train"]["sha256"] == digest(&cars.join("train.csv"))?
            && report.inputs["validation"]["sha256"] == sha256(&validation[..])?
            && labels.len() == 288
            && report.metric == "log_loss",
        "changed Cars recipe, grid or inputs"
    );
    let [single, shared] = &report.leaderboard;
    ensure!(single.model == json!({"width":32,"blocks":1}) && single.number == 1);
    ensure!(
        shared.model == json!({"width":32,"blocks":1,"shared_members":3}) && shared.number == 2
    );
    ensure!(single.training == shared.training);
    for trial in &report.leaderboard {
        for (fit, seed) in trial.runs.iter().zip(SEEDS) {
            fit.check(&labels, trial.number, seed)?;
        }
        let scores = trial.runs.each_ref().map(|fit| fit.score);
        let mean = scores.iter().sum::<f64>() / 3.;
        let variance = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / 3.;
        ensure!(mean == trial.mean_score && (variance.sqrt() - trial.stddev).abs() < 1e-12);
    }
    ensure!(
        single.mean_score <= shared.mean_score && report.selected_model == single.runs[0].model,
        "expected the first seed of the minimum mean loss trial"
    );
    Ok(report.leaderboard)
}
