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

    // ## 🚗 5 · Can a third seed change the winner?
    // Replay a [separate native CPU search](../benchmarks/README.md#car-evaluation-member-grid) on the same cars. The [second grid](../examples/cars/members.yaml) fixes width at 32 and dropout at zero. It compares a single network with three members trained together.
    //
    // Set `pairs` to `2`, then back to `3`. This cell reads the [guide’s saved scores](../design/member-grid.json) and trains nothing. Which model has lower mean **log loss ↓** each time?

    let pairs = 3;
    let members = Grid::load("../examples/cars/members.yaml".as_ref())?;
    let seeds = members.seeds.expect("paired seeds");
    let counts = members.shared_members.expect("member counts");
    let saved: [[serde_json::Value; 3]; 2] =
        serde_json::from_reader(std::fs::File::open("../design/member-grid.json")?)?;
    assert_eq!(counts, [1, 3]);
    assert_eq!(seeds, [42, 7, 123]);
    assert!((1..=seeds.len()).contains(&pairs));
    println!(
        "Seeds {:?} · {} fits",
        &seeds[..pairs],
        pairs * counts.len()
    );
    let mut means = [0.; 2];
    for (i, fits) in saved.iter().enumerate() {
        for (fit, &seed) in fits[..pairs].iter().zip(&seeds) {
            assert_eq!(fit["seed"], seed);
            let loss = fit["loss"].as_f64().expect("validation log loss");
            println!("{} member(s) · seed {seed} · {loss:.6}", counts[i]);
            means[i] += loss;
        }
        means[i] /= pairs as f64;
    }
    let winner = usize::from(means[1] < means[0]);
    println!(
        "Mean loss ↓ · Single {:.6} · Shared {:.6}",
        means[0], means[1]
    );
    println!("Selected: {} member(s) · seed {}", counts[winner], seeds[0]);

    // Shared wins on seeds 42 and 7. The larger loss on seed 123 reverses the result. The full search keeps seed 42 because it comes first in this grid. [Inspect a confident mistake](../docs/tuning.md#inspect-one-car-in-rust) on car 133.
    //
    // **Try next:** in a copy of the first grid, replace the dropout axis with `weight_decay: [0.0, 0.01, 0.05]`. Keep `test.csv` closed until the experiment design is final.
    Ok(())
}
