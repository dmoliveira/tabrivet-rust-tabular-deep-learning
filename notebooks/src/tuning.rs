pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🎛️ 07 · Does dropout help?
    //
    // **Car Evaluation · `cargo notebooks tuning`** · [Base classifier](../examples/cars/classifier.yaml) · [Grid](../examples/cars/grid.yaml)

    // ## 🧮 1 · Fix a budget before fitting
    // Two widths × two dropout settings × three seeds make 12 independent fits. Hold the split, patience, learning rate and AdamW decay fixed. Use the same seeds in every comparison.

    use tabrivet::{Backend, Config, Grid, Predictor, tune};
    let base = Config::load("../examples/cars/classifier.yaml".as_ref())?;
    let grid = Grid::load("../examples/cars/grid.yaml".as_ref())?;
    lab::settings!(base);
    println!(
        "Search · widths {:?} · dropout {:?} · seeds {:?}",
        grid.width, grid.dropout, grid.seeds
    );

    // ## 📊 2 · Compare mean validation log loss
    // **Log loss ↓** penalizes low probability on the true label. Lower is better. Standard deviation measures variation across these seeds on one split.

    let result = lab::timed("Search 12 fits", || tune(&base, &grid, run.join("grid")))?;
    let mut losses = Vec::new();
    for trial in &result.leaderboard {
        let name = format!(
            "{} · {:.0}%",
            trial.model.width,
            100. * trial.training.dropout
        );
        println!("Width · dropout {name:10} stddev {:.4}", trial.stddev);
        losses.push((name, trial.mean_score));
    }
    assert_eq!(result.leaderboard.len(), 4);
    lab::bars(
        &run.join("grid.svg"),
        "Validation · mean log loss ↓",
        &losses,
        4,
    )?;

    // ## 🌱 3 · Check which seed was selected
    // Rank the settings by mean loss, then take the first declared seed. Do not pick the seed with the lowest observed loss.

    let selected = Config::load(&result.selected_config)?;
    assert_eq!(selected.training.seed, 7);
    for fit in &result.leaderboard[0].runs {
        println!(
            "Seed {:3} · epoch {:2} · {:.4}",
            fit.seed, fit.best_epoch, fit.score
        );
    }

    // ## 🎯 4 · Inspect confidence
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
