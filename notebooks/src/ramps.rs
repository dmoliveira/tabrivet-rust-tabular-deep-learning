pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🪽 32 · How far up the ramp is 500 Hz?
    //
    // **UCI Airfoil Self-Noise · `cargo notebooks ramps`** · [Data and license](../examples/README.md#airfoil-self-noise) · [Scalar](../examples/airfoil/scalar.yaml) · [Ramp 5](../examples/airfoil/ramp5.yaml) · [Ramp 9](../examples/airfoil/ramp9.yaml)
    //
    // ![A microphone records the sound of air flowing over an airfoil.](../docs/assets/ramps.webp)
    //
    // A microphone picks up different sound levels at different frequencies. Can we predict the level in decibels (dB) more accurately if we give the network several small steps instead of one number? Each step fills **gradually**. That's a ramp.

    // ## 🎙️ 1 · Pick a reading
    // Hold the wind tunnel setting fixed and change the frequency. That's a **sweep**. Whole sweeps stay together: 64 for training and 21 for validation. Find 500 Hz in the first five validation readings.

    use tabrivet::{Config, Row, data, fit};
    let source = std::path::PathBuf::from("../examples/airfoil");
    let rows = csv::Reader::from_path(source.join("validation.csv"))?
        .deserialize::<[f64; 12]>()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(rows.len(), 307);
    for row in &rows[..5] {
        println!("{} Hz → {} dB", row[0], row[5]);
    }

    // ## 📏 2 · Find the knots
    // **Scalar** puts each number in training standard deviations from its mean. The two ramp recipes replace just frequency. They split the sorted training frequencies into roughly equal groups by count, not by Hz. The boundaries are called **knots**. Tied knots merge, so count the intervals we actually got.
    //
    // The CSV starts with frequency. All three recipes put it **last**. Value channels come first, then one missing flag per original number. Positions start at zero and `4..9` means positions 4 through 8.

    let features = [
        "angle_deg",
        "chord_m",
        "velocity_m_s",
        "displacement_m",
        "frequency_hz",
    ];
    let mut recipes = Vec::new();
    for (name, slug, bins) in [
        ("Scalar", "scalar", 0),
        ("Ramp 5", "ramp5", 5),
        ("Ramp 9", "ramp9", 9),
    ] {
        let cfg = Config::load(&source.join(format!("{slug}.yaml")))?;
        assert_eq!(cfg.data.train, source.join("train.csv").canonicalize()?);
        assert_eq!(
            cfg.data.validation,
            source.join("validation.csv").canonicalize()?
        );
        assert_eq!(cfg.schema.features, features);
        assert_eq!(cfg.schema.target, "scaled_spl_db");
        assert_eq!(cfg.training.seed, 42);
        assert_eq!(cfg.schema.piecewise_bins.len(), usize::from(bins > 0));
        if bins > 0 {
            assert_eq!(cfg.schema.piecewise_bins["frequency_hz"], bins);
        }
        let profile = data::inspect(&cfg)?.profile;
        let hz = profile.numeric_inputs().last().unwrap();
        if bins > 0 {
            assert_eq!(hz.edges.unwrap().len(), bins + 1);
        }
        assert_eq!(profile.inputs(), 4 + bins.max(1) + 5);
        println!(
            "{name} · {} inputs · Hz {:?} · missing at {}",
            profile.inputs(),
            hz.values,
            hz.missing
        );
        if let Some(edges) = hz.edges {
            println!("  Knots (Hz): {edges:?}");
        }
        recipes.push((name, slug, cfg));
    }

    // Between knots `a` and `b`, a ramp reads `(Hz − a) / (b − a)`. Below `a` it stays at 0. Above `b` it stays at 1. A first-layer weight can now give each interval its own slope. **Your turn:** look at the Ramp 5 knots. How many ramps should be full at 500 Hz?

    // ## 🧠 3 · Fit with seed 42
    // Keep the earliest epoch with the lowest validation RMSE. Save each model and its validation predictions separately. The timers cover fitting and export. Peak RAM at the end covers the whole process, including all three models.

    let mut models = Vec::new();
    for (name, slug, cfg) in &recipes {
        lab::settings!(cfg);
        let model = lab::timed(name, || fit(cfg, run.join(slug)))?;
        let path = run.join(format!("{slug}.csv"));
        lab::timed("Predict validation", || {
            model.predict_csv(&cfg.data.validation, &path, 512)
        })?;
        models.push(model);
    }

    // ## 🔎 4 · Read one row
    // Use the saved rules in each model. Read the frequency channels from left to right: full ramps, at most one partly full ramp, then empty ramps. Try `i = 3` for 400 Hz. Which channel moved? Rerun just this cell.

    {
        let i = 4_usize;
        let [hz, angle, chord, speed, thickness, db, ..] = rows[i];
        let raw = [angle, chord, speed, thickness, hz].map(|x| Some(x as f32));
        println!("{hz} Hz · measured {db} dB");
        for ((name, _, _), model) in recipes.iter().zip(&models) {
            let input = model.profile().numeric_inputs().last().unwrap();
            let batch = model.transform_batch(&[Row::new(&raw, &[])])?;
            let row = batch.row(0)?;
            println!(
                "{name} · Hz {:.3?} · missing {}",
                &row[input.values], row[input.missing]
            );
        }
    }

    // ## ✂️ 5 · Go past the ends
    // Keep the first wind tunnel setting. Probe Ramp 5 at and beyond both ends, then remove frequency. These are examples only. **Clipping** means that going farther makes no difference. Can you tell a missing reading from a low one without the flag?

    {
        let model = &models[1];
        let input = model.profile().numeric_inputs().last().unwrap();
        let knots = input.edges.unwrap();
        let low = knots[0] as f32;
        let high = knots[knots.len() - 1] as f32;
        let [_, angle, chord, speed, thickness, ..] = rows[0];
        let probes = [Some(low / 2.), Some(low), Some(high), Some(high * 2.), None];
        let numbers = probes.map(|hz| {
            let [a, c, v, d] = [angle, chord, speed, thickness].map(|x| Some(x as f32));
            [a, c, v, d, hz]
        });
        let batch = model.transform_batch(&numbers.each_ref().map(|r| Row::new(r, &[])))?;
        for (hz, row) in probes.into_iter().zip(batch.rows()) {
            let label = hz.map_or_else(|| "Missing".to_owned(), |x| format!("{x} Hz"));
            println!(
                "{label:>10} · {:?} · flag {}",
                &row[input.values.clone()],
                row[input.missing]
            );
        }
        assert_eq!(batch.row(0)?, batch.row(1)?);
        assert_eq!(batch.row(2)?, batch.row(3)?);
        assert_eq!(&batch.row(4)?[input.values], &[0.; 5]);
        assert_eq!(batch.row(4)?[input.missing], 1.);
    }

    // Missing and low both give five zeros. Only missing sets the flag. Every Airfoil reading here has a frequency, so the model never learned from a missing example.

    // ## 📊 6 · Which has less error?
    // Subtract the original dB reading from each prediction. Square the errors, take their mean, then take the square root. That's **RMSE ↓**. Each of the 307 validation readings counts once.

    let mut scores = Vec::new();
    for (name, slug, _) in &recipes {
        let predictions = csv::Reader::from_path(run.join(format!("{slug}.csv")))?
            .deserialize::<f64>()
            .collect::<csv::Result<Vec<_>>>()?;
        assert_eq!(predictions.len(), rows.len());
        let squared = predictions
            .iter()
            .zip(&rows)
            .map(|(prediction, row)| (prediction - row[5]).powi(2))
            .sum::<f64>();
        scores.push((*name, (squared / rows.len() as f64).sqrt()));
    }
    lab::bars(
        &run.join("rmse.svg"),
        "Validation row RMSE (dB) ↓",
        &scores,
        4,
    )?;

    // Find the shortest bar. Did nine ramps help more than five? Compare the input counts in step 2. Wider inputs also change the starting weights. We used one seed and the same validation sweeps to pick epochs and compare models, so this chart alone can't tell us why the errors differ.
    //
    // [Compare models of the same width](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/piecewise.html) on three seeds. Which inputs cost more memory during training?
    Ok(())
}
