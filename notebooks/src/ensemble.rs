pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🪶 33 · Three predictions or one?
    //
    // **UCI Airfoil Self-Noise · `cargo notebooks ensemble`** · [Data and license](../examples/README.md#airfoil-self-noise) · [Recipe](../examples/airfoil/regression.yaml) · [Seeds](../examples/ensemble.yaml)
    //
    // ![A kingfisher watches three pens trace a signal.](../docs/assets/ensemble.webp)
    //
    // A microphone measured **117.195 dB** at 200 Hz. Three networks give three different answers. Will averaging them get us closer? Try one reading, then check all 307 validation readings.

    // ## 🌱 1 · Change only the seed
    // A seed controls the starting weights and how training rows are shuffled. Each network sees the same 64 training sweeps. Keep the best validation epoch of each fit. Decide now: switch from seed 42 only if **RMSE drops at least 1%** and **MAE does not rise**.

    use tabrivet::{Backend, Config, Ensemble, Grid, Metrics, Prediction, Predictor, tune};
    let cfg = Config::load("../examples/airfoil/regression.yaml".as_ref())?;
    let grid = Grid::load("../examples/ensemble.yaml".as_ref())?;
    lab::settings!(cfg);
    let mut search = lab::timed("Three fits", || tune(&cfg, &grid, run.join("fits")))?;
    let trial = search.leaderboard.remove(0);
    let paths: Vec<_> = trial.runs.iter().map(|r| r.model.clone()).collect();
    assert_eq!(search.selected_model, paths[0]);
    for fit in &trial.runs {
        println!(
            "Seed {:3} · epoch {:3} · RMSE ↓ {:.4} dB",
            fit.seed, fit.best_epoch, fit.score
        );
    }
    println!("Mean of three RMSE scores: {:.4} dB", trial.mean_score);

    // ## 🎙️ 2 · Average the predictions
    // `Ensemble::load` keeps the three models in memory. It checks that they use the same features, units of normalization and network shape. We supply them in seed order: 42, 7, 123. The CSV already contains the natural logs used by this recipe.

    let mean = Ensemble::load(&paths)?;
    let readings = csv::Reader::from_path(&cfg.data.validation)?
        .deserialize::<[f64; 12]>()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(readings.len(), 307);
    println!("Input order: {:?}", mean.profile().schema.features);

    // ## 🔎 3 · Find a reading where the mean misses
    // Row numbers start at 1 after the header. Change `row` to `17`, then `171`, and rerun this cell. The bars show **absolute error ↓**: distance from the microphone reading. In which case is seed 42 closer than the mean?

    let row = 1_usize;
    let errors = {
        let r = &readings[row - 1];
        let inputs = [[11, 1, 6, 7, 8].map(|i: usize| Some(r[i] as f32))];
        let actual = r[5];
        println!("Row {row} · {} Hz · measured {actual:.3} dB", r[0]);
        let db = |p: &Prediction| match p {
            Prediction::Regression { prediction } => *prediction,
            _ => unreachable!(),
        };
        let mut sum = 0.;
        let mut errors = Vec::new();
        for fit in &trial.runs {
            let model = Predictor::load(&fit.model, Backend::Cpu)?;
            let value = db(&model.predict_batch(&inputs)?[0]);
            println!("Seed {:3} · {value:.3} dB", fit.seed);
            errors.push((format!("Seed {}", fit.seed), (value - actual).abs()));
            sum += value;
        }
        let value = db(&mean.predict_batch(&inputs)?[0]);
        assert_eq!(value, sum / 3.);
        println!("Mean prediction: {value:.3} dB");
        errors.push(("Mean".to_owned(), (value - actual).abs()));
        errors
    };
    lab::bars(
        &run.join("reading.svg"),
        &format!("Row {row} · absolute error ↓ (dB)"),
        &errors,
        3,
    )?;

    // ## 📊 4 · Score all 307 readings
    // **RMSE ↓** squares errors before averaging, so a few big misses count heavily. **MAE ↓** averages distances directly. Both are in dB. The SDK reads targets as float32; step 3 uses the original decimal reading. Compare the **RMSE of the mean prediction** with the **mean of three RMSE scores** from step 1.

    let scores = mean.evaluate(&cfg.data.validation, 512)?;
    let Metrics::Regression { rmse, mae, .. } = scores else {
        unreachable!()
    };
    let Metrics::Regression {
        rmse: first_rmse,
        mae: first_mae,
        ..
    } = trial.runs[0].metrics.clone()
    else {
        unreachable!()
    };
    let choose_mean = rmse <= 0.99 * first_rmse && mae <= first_mae;
    println!("Choose the mean? {choose_mean}");
    lab::bars(
        &run.join("validation.svg"),
        "Validation errors ↓ (dB)",
        &[
            ("RMSE · 42", first_rmse),
            ("RMSE · mean", rmse),
            ("MAE · 42", first_mae),
            ("MAE · mean", mae),
        ],
        4,
    )?;

    // ## 📂 5 · Load one model at a time
    // `stream` verifies all three files, then reopens each one for every batch. Try a batch size of `32` instead of `512`. How many more times must it reopen a file? The predictions should agree. The kernel's peak RAM includes training and the resident models, so use separate processes for a memory comparison.

    {
        let batch = 512;
        let streamed = Ensemble::stream(&paths)?;
        let check = lab::timed("Stream and score", || {
            streamed.evaluate(&cfg.data.validation, batch)
        })?;
        assert_eq!(check, scores);
        let reads = paths.len() * readings.len().div_ceil(batch);
        println!("{reads} reloads after initial verification");
    }

    // **Your turn:** if every dB of error costs the same, which score would you use? Compare your choice with the [validation rule and held-out results](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble.html).
    Ok(())
}
