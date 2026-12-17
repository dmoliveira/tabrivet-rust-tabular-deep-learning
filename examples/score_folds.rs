//! First run `cargo xtask score-folds --prepare runs/saved`, then
//! `cargo run --no-default-features --example score_folds -- runs/saved`.
use anyhow::{Context, Result, ensure};
use std::path::PathBuf;
use tabrivet::FoldExport;

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("pass the directory created by cargo xtask score-folds --prepare")?,
    );
    // ANCHOR: forecasts
    let history = FoldExport::open(root.join("Expanding-42"))?;
    let rolling = FoldExport::open(root.join("Rolling-42"))?;
    ensure!(history.source().sha256 == rolling.source().sha256);
    ensure!(history.first_source_row() == rolling.first_source_row());

    for (name, run) in [("Expanding", history), ("Rolling", rolling)] {
        let scores = run.score_predictions("examples/energy/train.csv", "appliances_wh", None)?;
        println!(
            "{name} · records {}–{} · RMSE ↓ {:.4} Wh",
            run.first_source_row(),
            run.source().rows,
            scores.report.metrics.score()
        );
    }
    // ANCHOR_END: forecasts

    // ANCHOR: motion
    let motion = FoldExport::open(root.join("motion-42"))?;
    let scores = motion.score_predictions("examples/motion/train.csv", "activity", None)?;
    println!("Motion · log loss ↓ {:.6}", scores.report.metrics.score());
    // ANCHOR_END: motion

    // ANCHOR: restaurants
    let diners = FoldExport::open(root.join("restaurants-42"))?;
    let lists = diners.score_ranking("examples/restaurants/train.csv", "rating", &[3, 10])?;
    for point in lists.report.at_k {
        println!(
            "Top {} · {} diners with a hit ↑ · recall ↑ {:.2}%",
            point.k,
            point.groups_with_hit,
            100. * point.recall
        );
    }
    // ANCHOR_END: restaurants
    Ok(())
}
