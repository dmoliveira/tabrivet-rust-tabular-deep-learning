pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # ⚡ 23 · What will the meter read in an hour?
    //
    // **Appliance energy · `cargo notebooks energy`** · [Forecast recipe](../examples/energy/forecast.yaml) · [Data and license](../examples/README.md#appliance-energy-forecasts) · [Interactive guide](../docs/energy.md)
    //
    // ![A kettle by a kitchen window, a spike in energy use and a clock.](../docs/assets/energy.webp)
    //
    // A meter reports every ten minutes. At 16:50, what will the 17:50 reading be? Predict **one ten-minute reading** in watt-hours (Wh), not the next hour’s total.

    // ## 🕰️ 1 · Set the clock
    // Follow one home in Luis Candanedo’s UCI data. Train on **12,669** readings and validate on **3,024** later ones. Leave five targets out at each boundary: when we make the first validation forecast, we already know the last training label. Keep the final **3,024** readings for testing.

    use tabrivet::{Config, data, fit};
    let config = Config::load("../examples/energy/forecast.yaml".as_ref())?;
    lab::settings!(config);
    let baseline = data::baseline(&config)?;
    let rows = {
        let mut file = csv::Reader::from_path(&config.data.validation)?;
        let headers = file.headers()?;
        assert_eq!(&headers[0], "target_time");
        assert_eq!(&headers[1], "origin_time");
        assert_eq!(&headers[2], "now_wh");
        assert_eq!(&headers[3], "day_ago_wh");
        assert_eq!(&headers[4], "week_ago_wh");
        assert_eq!(&headers[5], "mean_hour_wh");
        assert_eq!(&headers[14], "appliances_wh");
        file.records().collect::<csv::Result<Vec<_>>>()?
    };
    let n = rows.len();
    assert_eq!(n as u64, baseline.comparison.data.rows);
    println!("{} training · {n} validation", baseline.train.data.rows);
    println!(
        "Validation targets · {} to {}",
        &rows[0][0],
        &rows[n - 1][0]
    );

    // ## 🔎 2 · Stop at the last known reading
    // Choose a validation row `t` (0–3023). **Persistence** repeats `now_wh` from the forecast origin, `t − 6`. Yesterday and last week refer to the **target clock time**, 144 and 1,008 steps back.
    //
    // Trace up to six readings ending at the origin. Both averages end there too: 6 readings for the hour, 144 for the day. Lights and room sensors are current; only the target hour and weekday look ahead.

    let t = 1011usize;
    assert!(t < n, "Choose a validation row from 0 to {}", n - 1);
    let history = {
        let row = &rows[t];
        println!("Row {t} · forecast at {} for {}", &row[1], &row[0]);
        for (lag, col, name) in [
            (6, 2, "now_wh"),
            (144, 3, "day_ago_wh"),
            (1008, 4, "week_ago_wh"),
        ] {
            println!("{name:12} · t − {lag:4} · {} Wh", &row[col]);
            if t >= lag {
                assert_eq!(&row[col], &rows[t - lag][14]);
            }
        }
        let mut history = Vec::new();
        for past in &rows[t.saturating_sub(5)..=t] {
            history.push((past[1][5..16].to_owned(), past[2].parse::<f64>()?));
        }
        println!("Trailing hour mean · {:.2} Wh", row[5].parse::<f64>()?);
        history
    };
    lab::bars(
        &run.join("history.svg"),
        "Known readings · month-day and time · Wh",
        &history,
        0,
    )?;

    // ## 🧠 3 · Fit once, then reveal the reading
    // Keep the epoch with the lowest validation RMSE. Write one forecast per validation row in file order. The constant forecast uses the **training** mean.

    let model = lab::timed("Fit one forecast model", || {
        fit(&config, run.join("energy"))
    })?;
    let mean = model.profile().target.mean;
    assert_eq!(Some(mean), baseline.train.target.numeric.unwrap().mean);
    println!("Training mean · {mean:.2} Wh");
    println!("Model SHA-256 · {}", model.content_sha256());
    let path = run.join("predictions.csv");
    let count = lab::timed("Forecast validation", || {
        model.predict_csv(&config.data.validation, &path, config.training.batch_size)
    })?;
    assert_eq!(count, n as u64);
    let predictions = csv::Reader::from_path(&path)?
        .deserialize::<f64>()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(predictions.len(), n);

    // Compare the forecasts with the answer. Then try `t = 1017` in section 2 and rerun just the cell below. What happens when the spike itself becomes the last reading?

    println!(
        "{} · persistence {} Wh · model {:.1} Wh · observed {} Wh",
        &rows[t][0], &rows[t][2], predictions[t], &rows[t][14]
    );

    // ## 📊 4 · Which forecast misses by less?
    // **MAE** averages the absolute misses. **RMSE** squares each miss before averaging and taking the square root, so large misses count more. Both are in **Wh ↓**. Compare six forecasts on exactly the same targets. Can the network beat the last reading and the average of the last six?

    fn score(errors: &[[f64; 6]], method: usize) -> (f64, f64) {
        let mut squared = 0.;
        let mut absolute = 0.;
        for misses in errors {
            squared += misses[method].powi(2);
            absolute += misses[method];
        }
        let count = errors.len() as f64;
        ((squared / count).sqrt(), absolute / count)
    }
    let names = [
        "Persistence",
        "Day ago",
        "Week ago",
        "Training mean",
        "Trailing hour",
        "Model",
    ];
    let mut observed = Vec::new();
    let mut errors = Vec::new();
    for (row, &prediction) in rows.iter().zip(&predictions) {
        let actual = row[14].parse::<f64>()?;
        let guesses = [
            row[2].parse()?,
            row[3].parse()?,
            row[4].parse()?,
            mean,
            row[5].parse()?,
            prediction,
        ];
        observed.push(actual);
        errors.push(guesses.map(|guess| (guess - actual).abs()));
    }
    let mut rmse = Vec::new();
    let mut mae = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let (root, avg) = score(&errors, i);
        rmse.push((name.to_string(), root));
        mae.push((name.to_string(), avg));
    }
    lab::bars(&run.join("rmse.svg"), "Validation · RMSE (Wh) ↓", &rmse, 2)?;

    // Switch to MAE. Which simple forecast comes closest?

    lab::bars(&run.join("mae.svg"), "Validation · MAE (Wh) ↓", &mae, 2)?;

    // **Yes, on these 3,024 readings.** With the original recipe, the model beats persistence on RMSE (**86.32 vs 114.12 Wh**) and MAE (**48.87 vs 53.33 Wh**). The trailing hour is very close on MAE (**48.92 Wh**). Validation helped choose the epoch, so this is a comparison for one home during model selection.

    // ## ⚡ 5 · Do spikes tell a different story?
    // Change `spike_wh` to **300** and rerun from here without fitting again. Split by the **observed** target, not the forecast. This is **hindsight**: we cannot use the group to pick a forecast at the origin.
    //
    // Save all scores and sample counts in `scores.csv`. The chart compares the model with persistence (**Last**) on one scale.

    let spike_wh = 200.;
    let slices = {
        let mut spikes = Vec::new();
        let mut other = Vec::new();
        for (&actual, &misses) in observed.iter().zip(&errors) {
            if actual >= spike_wh {
                spikes.push(misses);
            } else {
                other.push(misses);
            }
        }
        assert!(
            !spikes.is_empty() && !other.is_empty(),
            "Choose a cutoff that leaves both groups populated"
        );
        println!(
            "Validation · {} spikes and {} other readings out of {n}",
            spikes.len(),
            other.len()
        );
        let mut file = csv::Writer::from_path(run.join("scores.csv"))?;
        file.write_record(["validation_slice", "forecast", "rows", "rmse_wh", "mae_wh"])?;
        let mut bars = Vec::new();
        for (label, group) in [
            ("All".to_owned(), &errors),
            (format!("≥ {spike_wh} Wh"), &spikes),
            (format!("< {spike_wh} Wh"), &other),
        ] {
            for (i, name) in names.iter().enumerate() {
                let (root, avg) = score(group, i);
                file.serialize((&label, name, group.len(), root, avg))?;
            }
            if label != "All" {
                bars.push((format!("Last {label}"), score(group, 0).1));
                bars.push((format!("Model {label}"), score(group, 5).1));
            }
        }
        file.flush()?;
        bars
    };
    lab::bars(
        &run.join("slices.svg"),
        "Validation · MAE (Wh) ↓ by observed reading",
        &slices,
        2,
    )?;

    // **At 200 Wh**, the model cuts MAE from **259.88 to 199.14 Wh** on 256 spikes. On the other 2,768 readings, persistence wins narrowly (**34.22 vs 34.97 Wh**).
    //
    // **Try it:** multiply each MAE by its group count. How can the smaller group decide the overall winner?
    Ok(())
}
