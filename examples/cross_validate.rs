//! Rank venues for new diners. Hold all of a diner's ratings out together.
use anyhow::Result;
use tabrivet::{Config, FoldOptions, Metrics, cross_validate};

fn main() -> Result<()> {
    let config = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
    let temp = tempfile::tempdir()?;
    // Ranking infers `diner` from schema.group. The original validation
    // diners choose each checkpoint, and never enter the outer scores.
    let report = cross_validate(&config, &FoldOptions::default(), temp.path().join("run"))?;
    for fold in &report.folds {
        println!(
            "Fold {} · {} ratings · selected epoch {}",
            fold.fold, fold.outer.rows, fold.best_epoch
        );
    }
    for (unit, scores) in [("diner", report.pooled), ("fold", report.equal_fold)] {
        if let Metrics::Ranking {
            ndcg_at_10,
            mrr_at_10,
            ..
        } = scores
        {
            println!("One vote per {unit} · NDCG@10 ↑ {ndcg_at_10:.5} · MRR@10 ↑ {mrr_at_10:.5}");
        }
    }
    println!("{:.3} s · {}", report.elapsed_seconds, report.memory);
    Ok(())
}
