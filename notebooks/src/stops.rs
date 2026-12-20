pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🚏 36 · How long until the bus?
    //
    // **Nine invented trips and UCI Smartphone HAR · `cargo notebooks stops`** · [Bus stops](../examples/stops/README.md) · [Motion recipe](../examples/motion/classifier.yaml) · [Data and license](../examples/README.md#smartphone-activities)
    //
    // ![A bus climbs from a busy market to a quiet hill.](../docs/assets/cross-validation.webp)
    //
    // A sign always promises **4 minutes**. At Market it misses by 1 minute eight times. At Hill it misses by 7 minutes once. Should a busy stop count more? First score the sign. Then see how well a model predicts at a stop it has never seen.

    // ## 🚌 1 · Count trips or stops
    // The `minutes` column is the actual wait. Count trips by `stop` to give each stop one vote. Check the result against `share`: 1/8 per Market trip and 1 for Hill’s only trip.

    use tabrivet::{
        Backend, Config, FoldOptions, PredictionColumns, PredictionCsv, Predictor, cross_validate,
        data::CsvFolds,
    };
    let bus = Config::load("../examples/stops/wait.yaml".as_ref())?;
    println!("{}", std::fs::read_to_string(&bus.data.train)?);
    let mut sign = PredictionCsv::new("minutes", PredictionColumns::Regression("forecast"));
    let trips = sign.report(&bus.data.train)?.report;
    let stops = sign.report_equal_groups(&bus.data.train, "stop")?.report;
    sign.weight_column = Some("share");
    assert_eq!(stops, sign.report(&bus.data.train)?.report);
    println!(
        "{} trips · {} stops",
        trips.metrics.rows(),
        stops.weight_sum
    );

    // ## 🧮 2 · When do you take the square root?
    // **RMSE ↓** is the square root of the mean squared error. Pool all trips, average each stop’s final RMSE, or pool squared errors with equal total weight per stop. Try `hill = 1.` instead of `7.` and rerun just this cell. It changes the hypothetical error, not the CSV.

    let sign_errors = {
        let hill = 7.0_f64;
        let pooled = ((8. + hill.powi(2)) / 9.).sqrt();
        let mean = (1. + hill) / 2.;
        let balanced = ((1. + hill.powi(2)) / 2.).sqrt();
        if hill == 7. {
            assert!((trips.metrics.score() - pooled).abs() < 1e-12);
            assert!((stops.metrics.score() - balanced).abs() < 1e-12);
        }
        [
            ("Per trip", pooled),
            ("Mean of stops", mean),
            ("Per stop", balanced),
        ]
    };
    lab::bars(
        &run.join("sign.svg"),
        "Sign · RMSE ↓ (min)",
        &sign_errors,
        3,
    )?;

    // ## 🌧️ 3 · Hold out a whole stop
    // Split **only** `train.csv`. Each stop forms one fold. Train on the other stop. Rain is the only feature. A third stop, **Bridge**, supplies the validation rows that pick the best epoch in both fits. The extra weights affect scoring only.

    lab::settings!(bus);
    let options = FoldOptions {
        group: Some("stop"),
        folds: 2,
        weight_column: Some("share"),
        ..Default::default()
    };
    let plan = CsvFolds::from_config(&bus, options.group, options.folds, options.split_seed)?;
    for (id, fold) in plan.plan().assignments() {
        println!("Hold out {id} in fold {fold}");
    }
    assert_eq!(plan.plan().fold("Bridge"), None);
    let waits = lab::timed("Two bus fits", || {
        cross_validate(&bus, &options, run.join("bus"))
    })?;
    for fold in &waits.folds {
        let model = Predictor::load(&fold.model, Backend::Cpu)?;
        let center = model.profile().target.mean;
        println!(
            "Fold {} · rows in training: {} · training mean {center:.1} min · selected epoch {} · {} held out",
            fold.fold, fold.train.rows, fold.best_epoch, fold.outer.rows
        );
        assert!((center - if fold.train.rows == 1 { 11. } else { 4. }).abs() < 1e-12);
    }

    // ## 🔎 4 · Check the trained models
    // Square each fold’s RMSE to recover its mean squared error. Multiply by its row count to recover the sum. The square root comes **after** pooling. Can you explain why the fitted models lose to the sign? One of them trained on just one rainy trip.

    let squared: f64 = waits
        .folds
        .iter()
        .map(|f| f.metrics.score().powi(2) * f.outer.rows as f64)
        .sum();
    let pooled = (squared / waits.source.rows as f64).sqrt();
    assert!((pooled - waits.pooled.score()).abs() < 1e-12);
    let by_stop = waits.weighted.as_ref().unwrap().pooled.metrics.score();
    let values = [
        ("Per trip", pooled),
        ("Mean of folds", waits.equal_fold.score()),
        ("Per stop", by_stop),
    ];
    lab::bars(&run.join("bus.svg"), "Models · RMSE ↓ (min)", &values, 3)?;

    // ## 📱 5 · Give each person a total weight of one
    // A person can have hundreds of overlapping phone windows. Count windows per `subject` in the source and add a scoring column to a new file. All 36 signal features stay the same. The original validation file contains four other people.

    let mut phone = Config::load("../examples/motion/classifier.yaml".as_ref())?;
    lab::settings!(phone);
    {
        let mut counts = std::collections::BTreeMap::<String, u32>::new();
        let mut input = csv::Reader::from_path(&phone.data.train)?;
        assert_eq!(&input.headers()?[0], "subject");
        for record in input.records() {
            *counts.entry(record?[0].to_string()).or_default() += 1;
        }
        println!("Windows per person: {counts:?}");
        let mut input = csv::Reader::from_path(&phone.data.train)?;
        phone.data.train = run.join("people.csv");
        let mut output = csv::Writer::from_path(&phone.data.train)?;
        output.write_record(input.headers()?.iter().chain(["share"]))?;
        for record in input.records() {
            let mut row = record?;
            let share = 1. / f64::from(counts[&row[0]]);
            row.push_field(&share.to_string());
            output.write_record(&row)?;
        }
        output.flush()?;
    }
    let options = FoldOptions {
        group: Some("subject"),
        weight_column: Some("share"),
        ..Default::default()
    };
    let dir = run.join("motion");
    let windows = lab::timed("Five phone fits", || cross_validate(&phone, &options, &dir))?;
    assert_eq!((windows.source.rows, windows.selection.rows), (5962, 1390));

    // ## 🧭 6 · Is one fold one person?
    // Reload each checkpoint. Score its held-out windows by person, then average the 17 individual losses. This should agree with `weighted.pooled`. A fold has **three or four** people, so averaging five fold losses answers a different question. Lower log loss ↓ means more probability on the true activity.

    let mut people = std::collections::BTreeMap::new();
    for f in &windows.folds {
        let file = dir.join(format!("fold-{:03}/outer.csv", f.fold));
        let net = Predictor::load(&f.model, Backend::Cpu)?;
        let report =
            net.grouped_classification_report(&file, "subject", phone.training.batch_size, &[])?;
        println!(
            "Fold {} · {} windows · {} people · loss {:.5}",
            f.fold,
            f.outer.rows,
            report.groups.len(),
            f.metrics.score()
        );
        for person in report.groups {
            assert!(
                people
                    .insert(person.group, person.scores.metrics.score())
                    .is_none()
            );
        }
    }
    assert_eq!(people.len(), 17);
    let per_person = people.values().sum::<f64>() / people.len() as f64;
    {
        let weighted = &windows.weighted.as_ref().unwrap().pooled;
        assert!((weighted.weight_sum - 17.).abs() < 1e-12);
        assert!((per_person - weighted.metrics.score()).abs() < 1e-12);
    }
    let losses = [
        ("Per window", windows.pooled.score()),
        ("Mean of folds", windows.equal_fold.score()),
        ("Per person", per_person),
    ];
    lab::bars(&run.join("motion.svg"), "Phone · log loss ↓", &losses, 6)?;

    // **Your turn:** find the two largest folds. Are their losses above or below the pooled loss? Which summary gives both of them less influence? [Compare three training seeds](../docs/cross-validation.md#count-windows-or-folds) on the same people.
    Ok(())
}
