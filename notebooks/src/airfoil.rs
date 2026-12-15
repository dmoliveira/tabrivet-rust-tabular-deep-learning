pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🪽 28 · At what frequency is the airfoil loudest?
    //
    // **Airfoil Self-Noise · `cargo notebooks airfoil`** · [Raw inputs](../examples/airfoil/raw.yaml) · [Log inputs](../examples/airfoil/regression.yaml)
    //
    // ![A fan blows air over an airfoil in a wind tunnel. A microphone records the sound.](../docs/assets/airfoil.webp)
    //
    // Each [UCI Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C) row gives a scaled sound pressure level in decibels (dB) at one frequency. Can we predict the shape of the curve for a new wind tunnel setting? Assume we know the flow’s displacement thickness before measuring the sound.

    // ## 🌬️ 1 · Hold out the whole sweep
    // Fix the angle of attack, chord length, air speed and displacement thickness. Vary frequency: that’s one **sweep**. A random row split could leave the neighboring frequencies of the same sweep in training. Check that the two files share no settings.

    use tabrivet::{Config, fit};
    let raw = Config::load("../examples/airfoil/raw.yaml".as_ref())?;
    let logged = Config::load("../examples/airfoil/regression.yaml".as_ref())?;
    assert_eq!(raw.data.train, logged.data.train);
    assert_eq!(raw.data.validation, logged.data.validation);
    fn read_rows(path: &std::path::Path) -> csv::Result<Vec<[f64; 12]>> {
        csv::Reader::from_path(path)?.deserialize().collect()
    }
    let train = read_rows(&raw.data.train)?;
    let rows = read_rows(&raw.data.validation)?;
    let mut sweeps: Vec<Vec<usize>> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let same = |other: &[f64; 12]| other[1..5] == row[1..5];
        assert!(!train.iter().any(same), "Shared wind tunnel setting");
        match sweeps.iter_mut().find(|ids| same(&rows[ids[0]])) {
            Some(ids) => ids.push(i),
            None => sweeps.push(vec![i]),
        }
    }
    assert_eq!((train.len(), rows.len(), sweeps.len()), (887, 307, 21));
    println!("887 training rows · 307 validation rows in 21 complete sweeps");

    // ## 🔬 2 · Build five inputs from one reading
    // Natural logs turn equal ratios into equal steps: 200 → 400 Hz moves as far as 400 → 800 Hz. Divide thickness by chord before taking its log. Keep the angle in degrees and the target in dB. Check the result against the CSV in recipe order. Try `i = 1`: which input changes?

    {
        let i = 0_usize;
        let [hz, angle, chord, speed, thickness, db, ..] = rows[i];
        let inputs = [
            hz.ln(),
            angle,
            chord.ln(),
            speed.ln(),
            (thickness / chord).ln(),
        ];
        println!("Raw: {:?} → {db} dB", &rows[i][..5]);
        println!("Logged: {inputs:.4?} → {db} dB");
        for (value, col) in inputs.into_iter().zip([11, 1, 6, 7, 8]) {
            assert!((value - rows[i][col]).abs() < 1e-12);
        }
    }

    // ## 🧠 3 · Fit twice with seed 42
    // Only the inputs change. Each network learns its scaling from training and keeps the epoch with the lowest validation RMSE. Save predictions in file order so we can revisit any sweep without fitting again.

    let mut predictions = [Vec::new(), Vec::new()];
    for (i, (name, config)) in [("raw", &raw), ("logged", &logged)].into_iter().enumerate() {
        println!("{name}: {:?}", config.schema.features);
        lab::settings!(config);
        let model = lab::timed("Fit and load best epoch", || fit(config, run.join(name)))?;
        let path = run.join(format!("{name}.csv"));
        lab::timed("Predict validation", || {
            model.predict_csv(&config.data.validation, &path, 512)
        })?;
        predictions[i] = csv::Reader::from_path(path)?
            .deserialize::<f64>()
            .collect::<csv::Result<Vec<_>>>()?;
        assert_eq!(predictions[i].len(), rows.len());
    }

    // ## 📊 4 · Does each reading or each setting count once?
    // A **row error** is predicted minus measured dB. Square the errors, average them and take one square root for **RMSE ↓**. An 18-row sweep then counts 1.8 times as much as a 10-row sweep.
    //
    // To weight **settings** equally, first average the squared errors within each sweep. Average those 21 means, then take the square root. Why would averaging 21 RMSEs give a different answer?

    fn mse(ids: &[usize], errors: &[f64]) -> f64 {
        ids.iter().map(|&i| errors[i].powi(2)).sum::<f64>() / ids.len() as f64
    }
    let errors = predictions.each_ref().map(|values| {
        values
            .iter()
            .zip(&rows)
            .map(|(p, r)| p - r[5])
            .collect::<Vec<f64>>()
    });
    let all = (0..rows.len()).collect::<Vec<_>>();
    let mut scores = Vec::new();
    for (name, misses) in ["Raw", "Logged"].into_iter().zip(&errors) {
        let total = sweeps.iter().map(|ids| mse(ids, misses)).sum::<f64>();
        scores.push((format!("{name} · rows"), mse(&all, misses).sqrt()));
        scores.push((
            format!("{name} · settings"),
            (total / sweeps.len() as f64).sqrt(),
        ));
    }
    lab::bars(
        &run.join("rmse.svg"),
        "Validation · RMSE (dB) ↓",
        &scores,
        3,
    )?;

    // **Seed 42:** raw has lower row RMSE (2.04 vs 2.45 dB). The separate recipe comparison averaged row RMSE over seeds 42, 7 and 123: **logged 2.48, raw 2.57 dB**. That’s why `regression.yaml` uses logs. Both comparisons use validation for model selection.

    // ## 📈 5 · Trace a whole sweep
    // Draw every measured point and both predictions at the same frequencies. Read frequency on a log scale. The table gives the same values in dB.
    //
    // **Your turn:** edit `sweep` (1–21, in order of first appearance) and rerun just this cell. For sweep 15, which model puts the peak at the measured frequency? Now try 12. At 200 Hz, how far off is each prediction?

    let (svg, table) = {
        let sweep = 15_usize;
        assert!((1..=21).contains(&sweep), "Choose a sweep from 1 to 21");
        let ids = &sweeps[sweep - 1];
        let [_, angle, chord, speed, thickness, ..] = rows[ids[0]];
        let title = format!(
            "Sweep {sweep} · {angle}° · chord {chord} m · speed {speed} m/s · thickness {thickness} m"
        );
        let mut points = Vec::new();
        for &i in ids {
            points.push([rows[i][0], rows[i][5], predictions[0][i], predictions[1][i]]);
        }
        points.sort_by(|a, b| a[0].total_cmp(&b[0]));
        for (name, misses) in ["Raw", "Logged"].into_iter().zip(&errors) {
            println!(
                "{name} · sweep RMSE ↓ {:.3} dB over {} rows",
                mse(ids, misses).sqrt(),
                ids.len()
            );
        }
        lab::spectrum(&title, &points)?
    };
    lab::save_svg(&run.join("sweep.svg"), &svg, &table)?;

    // **Check:** on sweep 15, measured and logged peak at **4,000 Hz**; raw peaks at **3,150 Hz**. On sweep 12 at 200 Hz, raw overshoots by **3.28 dB** and logged by **14.54 dB**. The logged model’s RMSE over all 16 frequencies is **6.34 dB**. Which curve would you trust near the low end of this sweep?
    Ok(())
}
