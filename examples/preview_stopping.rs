//! Compare margins on one restaurant ranker's recorded validation losses.
//! Pass its metrics.jsonl. No model, training data or training backend needed.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs::File,
    io::{BufRead, BufReader},
};
use tabrivet::{Config, Metrics};

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event {
    Epoch { epoch: usize, validation: Metrics },
    Start,
    Checkpoint,
    Stop,
    Resume,
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("pass the path to metrics.jsonl")?;
    let mut plan = Config::load("examples/restaurants/ranking.yaml".as_ref())?.training;
    // Store one loss per epoch so we can try several policies in one pass over the file.
    let mut losses = Vec::new();
    for line in BufReader::new(File::open(path)?).lines() {
        if let Event::Epoch { epoch, validation } = serde_json::from_str(&line?)? {
            ensure!(
                epoch == losses.len() + 1,
                "expected consecutive epochs starting at one"
            );
            ensure!(
                matches!(validation, Metrics::Ranking { .. }),
                "expected ranking metrics"
            );
            losses.push(validation.score()); // 1 − NDCG@10
            if epoch == plan.epochs as usize {
                break;
            }
        }
    }
    for margin in [0., 0.01] {
        plan.min_delta = margin;
        let result = plan.preview_stopping(losses.iter().copied())?;
        println!(
            "Margin {margin} · selected {} of {} epochs · validation NDCG@10 ↑ {:.6}",
            result.best_epoch,
            result.completed_epochs,
            1. - result.best_score
        );
    }
    Ok(())
}
