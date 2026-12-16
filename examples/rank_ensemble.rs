//! From the repository root:
//! `cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/ensemble.yaml --run runs/venues`
//! `cargo run --no-default-features --example rank_ensemble -- runs/venues/trial-001 runs/venues/top3.csv`
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use tabrivet::Ensemble;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let trial = args.next().context("pass a restaurant trial directory")?;
    let output = args.next().context("pass a new shortlist CSV path")?;
    ensure!(args.next().is_none(), "expected TRIAL OUTPUT");
    rank(&trial, &output)
}

// ANCHOR: rank
fn rank(trial: &Path, output: &Path) -> Result<()> {
    let paths = [42, 7, 123].map(|seed| trial.join(format!("seed-{seed}/best.safetensors")));
    let models = Ensemble::load(&paths)?;
    let csv = Path::new("examples/restaurants/validation.csv");
    let report = models.ranking_report(csv, 512, &[1, 3, 5, 10])?;
    for point in report.at_k {
        println!(
            "NDCG@{} ↑ {:.6} · MAP ↑ {:.6}",
            point.k, point.ndcg, point.map
        );
    }
    let rows = models.recommend_csv(csv, output, 512, "diner", "venue", 3)?;
    println!("{rows} recommendations in {}", output.display());
    Ok(())
}
// ANCHOR_END: rank
