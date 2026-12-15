pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🔔 35 · Who gets a vote?
    //
    // **Two invented recordings and UCI Spambase · `cargo notebooks listeners`** · [Bell CSV](../examples/bells/listeners.csv) · [Classifier YAML](../examples/spam/classifier.yaml) · [Data and license](../examples/README.md#spambase)
    //
    // ![Air passes around a wing toward two microphones.](../docs/assets/weighted-evaluation.webp)
    //
    // One listener heard a bell ring for **3 seconds**. Three heard it ring for **9 seconds**. You can predict either **6** or **8** seconds every time. Does the better prediction depend on whether you count recordings or listeners?

    // ## 🎧 1 · Score both predictions
    // Read the same two rows twice. The first time, both count equally. The second time, the `listeners` column decides how much each error counts. **RMSE ↓** squares the errors, averages them with those weights, then takes one square root.

    use tabrivet::{Config, Metrics, PredictionColumns, PredictionCsv, WeightedScores, fit};
    let bells = std::path::Path::new("../examples/bells/listeners.csv");
    println!("{}", std::fs::read_to_string(bells)?);
    let mut errors = Vec::new();
    for (unit, weight) in [("take", None), ("listener", Some("listeners"))] {
        for (column, seconds) in [("short", 6), ("long", 8)] {
            let mut csv = PredictionCsv::new("seconds", PredictionColumns::Regression(column));
            csv.weight_column = weight;
            let report = csv.report(bells)?.report;
            errors.push((format!("{seconds} s · per {unit}"), report.metrics.score()));
        }
    }
    lab::bars(&run.join("bell.svg"), "Bell · RMSE ↓ (s)", &errors, 3)?;

    // ## 🧮 2 · Find the tie
    // Predicting 6 misses by 3 either way. Predicting 8 misses by 5 on the short take and 1 on the long take. For three listeners on the long take, the weighted error is `√((25 + 3 × 1) / 4)`. Change `audience` to `2`, then `1`. Rerun this cell only.

    {
        let audience = 3.;
        let mut stream = WeightedScores::regression();
        stream.push(3., 8., 1.)?;
        stream.push(9., 8., audience)?;
        let report = stream.finish()?;
        println!(
            "{} listeners · RMSE ↓ {:.3} s · {:.2} effective rows",
            report.weight_sum,
            report.metrics.score(),
            report.effective_rows
        );
    }

    // ## ✉️ 3 · Let both classes count equally
    // Spambase has more ordinary messages than spam. Count each true label in **validation**. A message in a class of size `n` gets weight `1/n`, so the entire class has weight one. Write the weights to a **new scoring file**. The recipe still uses the original files.

    let cfg = Config::load("../examples/spam/classifier.yaml".as_ref())?;
    lab::settings!(cfg);
    let labeled = run.join("labeled.csv");
    {
        let mut reader = csv::Reader::from_path(&cfg.data.validation)?;
        let label = reader.headers()?.iter().position(|k| k == "spam").unwrap();
        let mut counts = [0u32; 2];
        for row in reader.records() {
            counts[row?[label].parse::<usize>()?] += 1;
        }
        println!("Other mail and spam: {counts:?}");
        assert!(counts.iter().all(|&n| n > 0));
        let mut reader = csv::Reader::from_path(&cfg.data.validation)?;
        let mut out = csv::Writer::from_path(&labeled)?;
        out.write_record(reader.headers()?.iter().chain(["report_weight"]))?;
        for row in reader.records() {
            let mut row = row?;
            let n = counts[row[label].parse::<usize>()?];
            row.push_field(&(1. / f64::from(n)).to_string());
            out.write_record(&row)?;
        }
        out.flush()?;
    }

    // ## 🌱 4 · Fit two networks and save the probabilities
    // Keep the same 57 features, training rows and validation rule. A different seed changes the initial parameters and shuffle. Score the fitted models directly with the new weights, then export every probability in validation order.

    let mut exports = Vec::new();
    for seed in [42, 123] {
        let mut recipe = cfg.clone();
        recipe.training.seed = seed;
        let model = lab::timed(&format!("Seed {seed}"), || {
            fit(&recipe, run.join(format!("seed-{seed}")))
        })?;
        let direct = model.evaluate_weighted(&labeled, "report_weight", 512)?;
        let path = run.join(format!("scores-{seed}.csv"));
        model.predict_csv(&cfg.data.validation, &path, 512)?;
        exports.push((seed, path, direct));
    }

    // ## 📊 5 · Does the same seed win?
    // Lower **log loss ↓** means better probabilities. With equal class weights, **accuracy ↑** is the mean of the two recalls. Compare the two pairs of bars. The saved probabilities and the direct logit scores should agree here. Neither comparison retrains a model.

    let mut losses = Vec::new();
    for (unit, weight) in [("row", None), ("class", Some("report_weight"))] {
        for (seed, path, direct) in &exports {
            let columns = PredictionColumns::Probabilities(&["probability_0", "probability_1"]);
            let mut csv = PredictionCsv::new("spam", columns);
            csv.scores = Some(path);
            csv.weight_column = weight;
            let report = csv.report(&labeled)?.report;
            let Metrics::Classification {
                log_loss, accuracy, ..
            } = report.metrics
            else {
                unreachable!()
            };
            if weight.is_some() {
                assert!((direct.metrics.score() - log_loss).abs() < 1e-10);
            }
            println!("{seed} · per {unit} · accuracy ↑ {accuracy:.6}");
            losses.push((format!("{seed} · per {unit}"), log_loss));
        }
    }
    lab::bars(&run.join("mail.svg"), "Validation · log loss ↓", &losses, 6)?;

    // **Your turn:** one seed gets three more ordinary messages right. The other catches two more spam messages. Why can one extra correct answer still lose on balanced accuracy? [Check the counts](../docs/weighted-evaluation.md#which-seed-wins) before looking at test results. Decide whose errors should count before you compare models.
    Ok(())
}
