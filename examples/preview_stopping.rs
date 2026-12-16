//! Replay a restaurant ranking log. Pass another run to try your own curve.
use anyhow::Result;
use std::path::PathBuf;
use tabrivet::{Metrics, StoppingGrid, StoppingOutcome};

fn main() -> Result<()> {
    let mut run = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| "examples/restaurants/seed-123".into());
    if run.ends_with("metrics.jsonl") {
        run.pop();
    }
    let grid = StoppingGrid {
        min_delta: &[0., 0.01],
        patience: &[5, 0],
        epochs: None, // use the saved cap, including any extensions
    };
    let report = grid.preview(run)?;
    for row in report.previews {
        print!("Margin {} · patience {} · ", row.min_delta, row.patience);
        match row.outcome {
            StoppingOutcome::Decided { preview, metrics } => {
                print!(
                    "selected {} of {} epochs · ",
                    preview.best_epoch, preview.completed_epochs
                );
                if let Metrics::Ranking { ndcg_at_10, .. } = metrics {
                    println!("validation NDCG@10 ↑ {ndcg_at_10:.6}");
                } else {
                    println!("validation {} ↓ {:.6}", report.metric, preview.best_score);
                }
            }
            StoppingOutcome::InsufficientHistory { required_epoch } => {
                println!("need validation at epoch {required_epoch}");
            }
        }
    }
    Ok(())
}
