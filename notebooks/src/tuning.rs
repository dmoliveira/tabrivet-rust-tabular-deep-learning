pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 07 · Does dropout help?
    //
    // **Car Evaluation · paired hyperparameter search** · Use the Rust kernel in `notebooks/` or `cargo notebooks tuning`. Re-run setup before refitting.

    // ## Fix a budget before fitting
    // Two widths × two dropout settings × three seeds make 12 independent fits. Hold the split, patience, learning rate and AdamW decay fixed. Use the same seeds in every comparison.

    use tabrivet::{Backend, Config, Grid, Predictor, tune};
    let base = Config::load("../examples/cars/classifier.yaml".as_ref())?;
    let grid = Grid::load("../examples/cars/grid.yaml".as_ref())?;
    println!("{grid:?}");

    // ## Compare mean validation log loss
    // **Log loss ↓** penalizes low probability on the true label. Lower is better. Standard deviation measures variation across these seeds on one split.

    let result = tune(&base, &grid, run.join("grid"))?;
    println!("width  dropout   loss ↓   stddev");
    for trial in &result.leaderboard {
        println!(
            "{:5}  {:7.1}   {:.4}   {:.4}",
            trial.model.width, trial.training.dropout, trial.mean_score, trial.stddev
        );
    }
    assert_eq!(result.leaderboard.len(), 4);

    // ## Check which seed was selected
    // Rank the settings by mean loss, then take the first declared seed. Do not pick the seed with the lowest observed loss.

    let selected = Config::load(&result.selected_config)?;
    assert_eq!(selected.training.seed, 7);
    for fit in &result.leaderboard[0].runs {
        println!(
            "Seed {:3} · epoch {:2} · {:.4}",
            fit.seed, fit.best_epoch, fit.score
        );
    }

    // ## Inspect confidence
    // **Brier score ↓** measures squared probability error. **Calibration error ↓** compares confidence with the fraction correct in each confidence band. Lower is better for both.

    let chosen = Predictor::load(&result.selected_model, Backend::Cpu)?;
    let report = chosen.classification_report(&base.data.validation, 128)?;
    println!(
        "Brier ↓ {:.4} · calibration error ↓ {:.4}",
        report.brier_score, report.expected_calibration_error
    );
    assert_eq!(report.metrics.rows(), 288);

    // **Try next:** replace the dropout axis with `weight_decay: [0.0, 0.01, 0.05]` in a copy of the grid. Keep `test.csv` closed until the experiment design is final.
    Ok(())
}
