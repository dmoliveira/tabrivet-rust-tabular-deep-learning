pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🫖 41 · Can you use the 15:40 reading?
    //
    // **UCI Appliances Energy Prediction · `cargo notebooks kettle`** · [Data and license](../examples/README.md#appliance-energy-forecasts) · [Forecast recipe](../examples/energy/forecast.yaml) · [Move the clock](../docs/time-folds.md#move-the-clock)
    //
    // ![A kettle, a wren and a clock beside three views of one house.](../docs/assets/time-folds.webp)
    //
    // At 15:30, forecast the meter reading at 16:30. A reading from 15:40 would help, but we don’t have it yet. This matters even if we only use that reading to **choose when to stop training**.

    // ## ⏱️ 1 · Reserve two later weeks
    // Use only the training file from [lesson 23](energy.ipynb). Each row predicts one ten-minute reading an hour ahead. Reserve 1,008 rows to pick a checkpoint and the next 1,008 after a gap to measure its error. Leave the same gap before selection.

    use tabrivet::{
        Config,
        data::{CsvTimeFolds, TimeAxis, TimeSplit},
        fit,
    };
    let recipe = Config::load("../examples/energy/forecast.yaml".as_ref())?;
    lab::settings!(recipe);
    let clock = TimeAxis::new("target_time").with_origin("origin_time");
    let options = TimeSplit {
        test_rows: Some(1008),
        selection_rows: 1008,
        gap: 5,
        ..Default::default()
    };
    let expanding = CsvTimeFolds::from_config(&recipe, clock.clone(), options)?;
    for (i, w) in expanding.summary().windows.iter().enumerate() {
        println!("Fold {i} · train {:?} · evaluate {:?}", w.train, w.test);
    }

    // ## 🕞 2 · Try to use a future answer
    // Change `gap` from `4` to `5` and rerun just this cell. A forecast made six steps before its target can use the reading at its origin. That leaves **five intervening rows**. The two fits below always use the checked five-row gaps from step 1.

    let gap = 4;
    match CsvTimeFolds::from_config(&recipe, clock.clone(), TimeSplit { gap, ..options }) {
        Ok(plan) => println!("Gap {gap} accepted · {:?}", plan.summary().windows[0]),
        Err(error) => println!("Gap {gap} rejected · {error:#}"),
    }

    // ## 📅 3 · Keep four weeks or all earlier rows?
    // Compare **Rolling** (28 days) with **Expanding** (all earlier rows). Start at fold 0. Only the training start moves. Check that both models will use exactly the same readings to pick the checkpoint and score the week.

    let rolling = CsvTimeFolds::from_config(
        &recipe,
        clock.clone(),
        TimeSplit {
            max_train_rows: Some(4032),
            ..options
        },
    )?;
    let fold = 0;
    for (name, plan) in [("expanding", &expanding), ("rolling", &rolling)] {
        let window = &plan.summary().windows[fold];
        println!("{name} · {window:?}");
        plan.write(fold, &run.join(name))?;
    }
    for file in ["validation.csv", "test.csv"] {
        assert_eq!(
            std::fs::read(run.join("expanding").join(file))?,
            std::fs::read(run.join("rolling").join(file))?
        );
    }

    // ## 🧠 4 · Fit each network on its own history
    // Each generated recipe learns scales from `train.csv` and chooses its best epoch on `validation.csv`. Keep the seed fixed at 42. After fitting, export predictions for `test.csv` in row order.

    let (all, recent) = {
        let forecast = |name: &str| -> anyhow::Result<Vec<f64>> {
            let dir = run.join(name);
            let config = Config::load(&dir.join("config.yaml"))?;
            let model = lab::timed(name, || fit(&config, dir.join("model")))?;
            println!(
                "{name} · training mean {:.2} Wh",
                model.profile().target.mean
            );
            let output = dir.join("predictions.csv");
            let count =
                model.predict_csv(&dir.join("test.csv"), &output, config.training.batch_size)?;
            assert_eq!(count, 1008);
            Ok(csv::Reader::from_path(output)?
                .deserialize()
                .collect::<csv::Result<_>>()?)
        };
        (forecast("expanding")?, forecast("rolling")?)
    };

    // ## 🧾 5 · Line up the forecasts
    // A third forecast simply repeats the last known reading. Save all three with their origin and target clocks in `forecasts.csv`. The first evaluation origin must coincide with the last selection label.

    let readings = {
        let mut source = csv::Reader::from_path(run.join("expanding/test.csv"))?;
        let header = source.headers()?;
        assert_eq!((&header[0], &header[1]), ("target_time", "origin_time"));
        assert_eq!((&header[2], &header[14]), ("now_wh", "appliances_wh"));
        let mut file = csv::Writer::from_path(run.join("forecasts.csv"))?;
        file.write_record([
            "origin_time",
            "target_time",
            "last_wh",
            "expanding_wh",
            "rolling_wh",
            "observed_wh",
        ])?;
        let mut readings = Vec::new();
        for (i, row) in source.records().enumerate() {
            let row = row?;
            let last = row[2].parse::<f64>()?;
            let observed = row[14].parse::<f64>()?;
            file.serialize((&row[1], &row[0], last, all[i], recent[i], observed))?;
            readings.push((row, [last, all[i], recent[i]], observed));
        }
        file.flush()?;
        assert_eq!(readings.len(), 1008);
        readings
    };
    let selected = csv::Reader::from_path(run.join("expanding/validation.csv"))?
        .records()
        .last()
        .expect("One week of selection readings")?;
    assert_eq!(selected[0], readings[0].0[1]);
    println!("Last selection reading = first origin · {}", &selected[0]);

    // ## 🔎 6 · Inspect one large miss
    // At offset **394**, the meter jumps to 860 Wh. Does either network beat the last reading? Try `offset = 0`, then `6`. The first target has become the latest known reading.

    let offset = 394;
    assert!(offset < readings.len(), "Choose offset 0 to 1007");
    let names = ["Last reading", "Expanding", "Rolling"];
    let reading = {
        let (row, guesses, actual) = &readings[offset];
        println!("Forecast at {} for {}", &row[1], &row[0]);
        let mut bars = names.into_iter().zip(*guesses).collect::<Vec<_>>();
        bars.push(("Observed", *actual));
        bars
    };
    lab::bars(&run.join("reading.svg"), "One reading · Wh", &reading, 2)?;

    // ## 📊 7 · Score the full week
    // **RMSE ↓** gives extra weight to large misses. **MAE ↓** averages the distance from the answer. Both are in watt-hours; lower is better. Does changing the metric change which training history wins?

    let mut rmse = Vec::new();
    let mut mae = Vec::new();
    for (i, name) in names.into_iter().enumerate() {
        let mut absolute = 0.;
        let mut squared = 0.;
        for (_, guesses, actual) in &readings {
            let error = guesses[i] - actual;
            squared += error * error;
            absolute += error.abs();
        }
        let n = readings.len() as f64;
        rmse.push((name, (squared / n).sqrt()));
        mae.push((name, absolute / n));
    }
    lab::bars(&run.join("rmse.svg"), "Weekly RMSE ↓ · Wh", &rmse, 4)?;

    lab::bars(&run.join("mae.svg"), "Weekly MAE ↓ · Wh", &mae, 4)?;

    // **One week can mislead.** With seed 42 on fold 0, Rolling has lower RMSE but higher MAE. Switch the [interactive comparison](../docs/time-folds.md#move-the-clock) from seed 42 to the three-seed mean. Does the RMSE advantage survive? Then compare the [pooled errors over five weeks](../docs/time-folds.md#which-history-worked-better).
    Ok(())
}
