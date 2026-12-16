//! Rank venues for new diners. Hold all of a diner's ratings out together.
use anyhow::{Result, ensure};
use tabrivet::{Config, FoldOptions, FoldOutputs, Metrics, RankingCsv};

fn main() -> Result<()> {
    let config = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
    let temp = tempfile::tempdir()?;
    // Ranking infers `diner` from schema.group. The original validation
    // diners choose each checkpoint, and never enter the outer scores.
    let outputs = FoldOutputs {
        out_of_fold: true,
        ..Default::default()
    };
    let report =
        FoldOptions::default().run_with(&config, &temp.path().join("run"), outputs, None)?;
    for fold in &report.folds {
        println!(
            "Fold {} · {} ratings · selected epoch {}",
            fold.fold, fold.outer.rows, fold.best_epoch
        );
    }
    // Change the length of the recommendation list without refitting.
    // The original training CSV holds the grades in the same order.
    let file = report.out_of_fold.unwrap();
    let mut csv = RankingCsv::new("diner", "rating");
    csv.scores = Some(&file.path);
    let scores = csv.report(&config.data.train, &[1, 3, 5, 10])?;
    ensure!(scores.input_sha256 == report.source.sha256);
    ensure!(scores.scores_sha256 == Some(file.sha256));
    println!("{} held-out ratings · {} CSV bytes", file.rows, file.bytes);
    for point in scores.report.at_k {
        println!(
            "Top {} · MAP ↑ {:.5} · Recall ↑ {:.5}",
            point.k, point.map, point.recall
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
    println!(
        "Fit and export: {:.3} s · {}",
        report.elapsed_seconds, report.memory
    );
    Ok(())
}
