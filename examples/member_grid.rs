//! Preview the paired Cars search, then inspect one mistake in its saved models.
use anyhow::{Result, ensure};
use clap::Parser;
use std::path::PathBuf;
use tabrivet::{Backend, Config, Grid, Prediction, Predictor};

#[derive(Parser)]
struct Args {
    /// The member-count grid. Also accepts @data/cars/members.yaml.
    #[arg(long, default_value = "examples/cars/members.yaml")]
    grid: PathBuf,
    /// Directory from a completed `tune` run. Omit for a preview.
    #[arg(long)]
    models: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    // ANCHOR: plan
    let base = Config::load("examples/cars/classifier.yaml".as_ref())?;
    let grid = Grid::load(&args.grid)?;
    let plan = grid.plan(&base)?;
    println!("{} fits · seeds {:?}", plan.fits, plan.seeds);
    for trial in &plan.trials {
        let count = trial.model.shared_members;
        println!("Trial {}: {count} member(s) per fit", trial.number);
    }
    // ANCHOR_END: plan
    let Some(root) = args.models else {
        return Ok(());
    };

    // Validation car 133, counting from 1 after the header. True grade: 0.
    let car = ["med", "med", "2", "more", "small", "high"].map(Some);
    for trial in &plan.trials {
        for seed in &plan.seeds {
            let path = root.join(format!(
                "trial-{:03}/seed-{seed}/best.safetensors",
                trial.number
            ));
            let model = Predictor::load(&path, Backend::Cpu)?;
            let profile = model.profile();
            ensure!(
                profile.schema == base.schema && profile.model == trial.model,
                "expected the Cars member grid at {}",
                path.display()
            );
            let Prediction::Classification {
                prediction,
                probabilities,
            } = model.predict_mixed(&[], &car)?
            else {
                anyhow::bail!("expected a classifier");
            };
            println!(
                "{} member(s) · seed {seed} · predicted {prediction} · P(grade 0) {:.2}%",
                trial.model.shared_members,
                probabilities[0] * 100.
            );
        }
    }
    Ok(())
}
