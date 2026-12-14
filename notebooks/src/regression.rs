pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🚗 02 · Can we beat a constant prediction?
    //
    // **Auto MPG · `cargo notebooks regression`** · [Regression recipe](../examples/mpg/regression.yaml)
    //
    // ![Two cars exchange a card holding weight and engine power](../docs/assets/shuffles.webp)

    // ## 🗓️ 1 · What changed in the newer cars?
    // The target is miles per gallon. Origin is a category, even though the codes look like numbers. A blank horsepower value is missing, not zero.

    use tabrivet::{Config, Metrics, PermutationOptions, data, fit};
    let config = Config::load("../examples/mpg/regression.yaml".as_ref())?;
    lab::settings!(config);
    let columns = ["horsepower", "weight", "year", "mpg"];
    let report = lab::timed("Compare inputs", || data::describe(&config, &columns))?;
    println!(
        "{} train · {} validation",
        report.train.rows, report.comparison.rows
    );
    println!("Feature        Missing: train / later   Above training max");
    for col in &report.numeric {
        println!(
            "{:14} {:>14} / {:<7} {:>18}",
            col.name,
            col.train.missing,
            col.comparison.missing,
            col.above_train_max.unwrap()
        );
    }

    // ## 🟩 2 · Read the training heatmap
    // **Pearson r** describes a linear relationship. Near +1, values rise together. Near −1, one tends to fall as the other rises. Each pair uses only cars with both values. Why do the horsepower cells show 278 cars?

    let mut text = String::from("Training · Pearson r\n");
    for pair in &report.correlations {
        let r = pair.pearson.map_or("n/a".into(), |x| format!("{x:+.2}"));
        text.push_str(&format!(
            "{} × {}: {r} · {} pairs\n",
            pair.left, pair.right, pair.pairs
        ));
    }
    lab::save_svg(
        &run.join("correlations.svg"),
        &report.correlation_svg()?,
        &text,
    )?;

    // Two training cars lack horsepower. Weight and horsepower move together (+0.86). Heavier cars tend to get fewer miles per gallon (−0.89). These associations alone cannot tell us how the network will use the inputs.

    // ## 🧠 3 · Train on 1970–78, validate on 1979–80
    // **All 58** validation years exceed the training maximum. That is intentional: the model must predict later cars. Fit all transforms on training only.

    let model = lab::timed("Fit fuel economy", || fit(&config, run.join("mpg")))?;
    let metrics = model.evaluate(&config.data.validation, 64)?;
    if let Metrics::Regression {
        mae, r2: Some(r2), ..
    } = &metrics
    {
        println!("Validation · MAE ↓ {mae:.2} mpg · R² ↑ {r2:.3}");
    }

    // ## 📊 4 · Compare against the training mean
    // **MAE ↓** is the average absolute miss. **RMSE ↓** gives large misses more weight. Both are in mpg; lower is better. **R² ↑** is best at 1. Zero matches predicting the validation mean.
    //
    // Compare both predictions on the same 58 cars. Our baseline uses the **training** mean. The first CSV column is `mpg`.

    let mean = model.profile().target.mean;
    let mut squared = 0.;
    let mut reader = csv::Reader::from_path(&config.data.validation)?;
    assert_eq!(&reader.headers()?[0], "mpg");
    for row in reader.records() {
        let mpg = row?[0].parse::<f64>()?;
        squared += (mpg - mean).powi(2);
    }
    let baseline = (squared / metrics.rows() as f64).sqrt();
    assert_eq!(metrics.rows(), 58);
    lab::bars(
        &run.join("rmse.svg"),
        "Validation · RMSE in mpg ↓",
        &[("Training mean", baseline), ("Network", metrics.score())],
        2,
    )?;

    // ## 🧩 5 · Predict with missing horsepower
    // Follow the YAML order: cylinders, displacement, horsepower, weight, acceleration, year. Pass origin in the second slice.

    {
        let car = [
            Some(4.),
            Some(105.),
            None,
            Some(2200.),
            Some(15.),
            Some(80.),
        ];
        let rows = [tabrivet::Row::new(&car, &[Some("2")])];
        let inputs = model.transform_batch(&rows)?;
        let encoded = inputs.row(0)?;
        println!(
            "Values: {:?}\nMissing: {:?}\nOrigin: {:?}",
            &encoded[..6],
            &encoded[6..12],
            &encoded[12..]
        );
        let predictions = model.predict_transformed(&inputs)?;
        assert_eq!(predictions, model.predict_mixed_batch(&rows)?);
        println!("{:?}", predictions[0]);
    }

    // The third normalized value is zero. Its missing flag is one, so the model can distinguish a blank from average horsepower. The same 17 inputs give the same answer through either API.

    // ## 🔀 6 · Which features matter on these cars?
    // Shuffle one feature at a time. A large increase in RMSE suggests the model relies on it. Correlated measurements can mask each other.

    let options = PermutationOptions {
        repeats: 10,
        seed: 42,
        sample_rows: None,
    };
    let effects = lab::timed("Shuffle 7 inputs × 10", || {
        model.permutation_importance(&config.data.validation, 64, options)
    })?;
    for effect in &effects.features {
        println!(
            "{:14} {:+.3} ± {:.3} mpg",
            effect.feature, effect.loss_increase, effect.stddev
        );
    }
    assert_eq!(effects.features.len(), 7);

    // ## 🚙 7 · What if weight and horsepower travel together?
    // A light car can get a heavy car’s horsepower when we shuffle just one column. Move the two measurements from the **same car** to keep the pair intact. We leave fuel economy and the other inputs in place.

    let paired = lab::timed("Shuffle separately and together", || {
        model.grouped_permutation_importance(
            &config.data.validation,
            64,
            options,
            &[&["weight"], &["horsepower"], &["weight", "horsepower"]],
        )
    })?;
    assert_eq!(paired.baseline, metrics);
    let mut csv = csv::Writer::from_path(run.join("shuffles.csv"))?;
    csv.write_record(["shuffle", "inputs", "rmse_increase", "rmse"])?;
    for group in &paired.groups {
        let inputs = group.features.join(" + ");
        println!("{inputs:22} {:+.2} mpg on average", group.loss_increase);
        for (i, change) in group.per_shuffle.iter().enumerate() {
            csv.serialize((i + 1, &inputs, change, metrics.score() + change))?;
        }
    }
    csv.flush()?;

    // ## 🔍 8 · Does the result depend on the shuffle?
    // Leave `shuffle` at **0** for the mean, or try **5** and **9**. In each round the three experiments reuse the same row order. The bars show the **resulting error**, so shorter is better.

    let shuffle = 0;
    assert!(shuffle <= paired.repeats);
    let mut scores = vec![("Original".to_string(), metrics.score())];
    for group in &paired.groups {
        let change = if shuffle == 0 {
            group.loss_increase
        } else {
            group.per_shuffle[shuffle - 1]
        };
        let name = if group.features.len() == 2 {
            "Both".to_string()
        } else {
            group.features[0].clone()
        };
        scores.push((name, metrics.score() + change));
    }
    let which = if shuffle == 0 {
        format!("Mean of {}", paired.repeats)
    } else {
        format!("Shuffle {shuffle}")
    };
    lab::bars(
        &run.join("shuffles.svg"),
        &format!("{which} · validation RMSE in mpg ↓"),
        &scores,
        2,
    )?;

    // RMSE went from **4.17** to **9.47 mpg** on average. The joint increase (**5.30**) was larger than either individual increase in every round. Don't add the individual effects to estimate a joint effect. The network can use both signals at once.
    //
    // **Try next:** set horsepower to `Some(85.)` in step 5. A prediction change describes this model, not the effect of modifying a real car.
    Ok(())
}
