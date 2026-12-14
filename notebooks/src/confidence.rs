pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🔤 14 · How sure is the first guess?
    //
    // **UCI Letter Recognition · `cargo notebooks confidence`** · [Recipe](../examples/letters/classifier.yaml) · [Data and splits](../examples/README.md)
    //
    // If a classifier says “85% sure” a hundred times, we'd like about 85 answers to be right. Can we bring confidence closer to accuracy without changing a single first guess?

    // ## 🗂️ 1 · Give each letter one job
    // Each row describes a distorted capital letter with 16 measurements. Identical inputs stay together. We use four separate files:
    //
    // | File | Rows | Job |
    // | --- | ---: | --- |
    // | `train.csv` | 12,136 | Learn the network weights |
    // | `validation.csv` | 1,891 | Pick the best epoch |
    // | `calibration.csv` | 2,963 | Fit one temperature with the weights frozen |
    // | `test.csv` | 3,010 | Compare both versions after fitting |

    use tabrivet::{Config, Row, fit};
    let data = std::path::PathBuf::from("../examples/letters");
    let config = Config::load(&data.join("classifier.yaml"))?;
    lab::settings!(config);
    let batch = config.training.batch_size;
    let test = data.join("test.csv");

    // ## 🌡️ 2 · Fit one dial
    // Divide every class score (logit) by the same positive **T** before converting scores to probabilities. **T = 1** leaves them alone. **T > 1** softens the first guess; **T < 1** sharpens it. Neither can swap two scores.
    //
    // Fit T by minimizing calibration log loss between T = 0.25 and 4. The calibration result shows what we optimized. Only the separate test reports tell us whether it helped on new letters.
    //
    // Save both rankings for each test letter so we can inspect any example later. The first CSV field is the answer (A = 0 through Z = 25). Only the 16 remaining fields go into the model.

    let labels_and_inputs = csv::Reader::from_path(&test)?
        .deserialize::<(usize, [f32; 16])>()
        .collect::<Result<Vec<_>, _>>()?;
    let (t, digest, original, scaled, before, after) = {
        let model = lab::timed("Train and select", || fit(&config, run.join("letters")))?;
        let (temperature, calibration) = lab::timed("Fit temperature", || {
            model.fit_temperature(&data.join("calibration.csv"), batch)
        })?;
        temperature.save(&run.join("temperature.json"))?;
        let t = temperature.value();
        println!("T = {t:.6} · calibration rows: {}", calibration.rows);
        println!(
            "Calibration log loss ↓: {:.6} → {:.6}",
            calibration.log_loss_before, calibration.log_loss_after
        );
        let original = lab::timed("Test unscaled", || {
            model.classification_report(&test, batch)
        })?;
        let scaled = lab::timed("Test scaled", || {
            model
                .temperature_scaled(&temperature)?
                .classification_report(&test, batch)
        })?;
        let (before, after) = {
            let inputs = labels_and_inputs
                .iter()
                .map(|(_, x)| x.map(Some))
                .collect::<Vec<_>>();
            let rows = inputs.iter().map(|x| Row::new(x, &[])).collect::<Vec<_>>();
            (
                model.top_classes_batch(&rows, 26)?,
                model
                    .temperature_scaled(&temperature)?
                    .top_classes_batch(&rows, 26)?,
            )
        };
        (
            t,
            model.content_sha256().to_owned(),
            original,
            scaled,
            before,
            after,
        )
    };

    // ## 📊 3 · Compare on the same test letters
    // **Log loss ↓** penalizes giving very little probability to the true letter. **Brier score ↓** adds up squared probability errors across all 26 letters, then averages over rows. **Expected calibration error (ECE) ↓** compares confidence with accuracy in ten bands, weighting each absolute gap by its share of rows.
    //
    // **Accuracy ↑** counts correct first guesses. Check every shortlist size too: a better probability needn't mean a better rank.

    assert_eq!(original.top_k_accuracy, scaled.top_k_accuracy);
    assert_eq!(original.confusion_matrix, scaled.confusion_matrix);
    for (a, b) in before.iter().zip(&after) {
        assert!(a.iter().map(|g| g.class).eq(b.iter().map(|g| g.class)));
    }
    println!(
        "Same order for all 26 letters on {} test rows",
        before.len()
    );
    let mut csv = csv::Writer::from_path(run.join("comparison.csv"))?;
    csv.write_record([
        "version",
        "seed",
        "content_sha256",
        "temperature",
        "rows",
        "accuracy",
        "log_loss",
        "brier_score",
        "expected_calibration_error",
    ])?;
    println!("Test       Accuracy ↑   Log loss ↓    Brier ↓      ECE ↓");
    for (name, value, report) in [("Unscaled", 1., &original), ("Scaled", t, &scaled)] {
        let accuracy = report.top_k_accuracy[0].accuracy;
        let loss = report.metrics.score();
        let brier = report.brier_score;
        let ece = report.expected_calibration_error;
        println!("{name:10} {accuracy:10.6} {loss:12.6} {brier:10.6} {ece:10.6}");
        csv.serialize((
            name,
            config.training.seed,
            &digest,
            value,
            report.metrics.rows(),
            accuracy,
            loss,
            brier,
            ece,
        ))?;
    }
    csv.flush()?;
    lab::bars(
        &run.join("loss.svg"),
        "Test · mean log loss ↓",
        &[
            ("Unscaled", original.metrics.score()),
            ("Scaled", scaled.metrics.score()),
        ],
        6,
    )?;

    // ## 🎯 4 · Check the 85% claim
    // Group first guesses from 80% up to (but excluding) 90% confidence. Compare the average promise with the fraction correct. The goal is a small gap, not the longest bar.

    let mut bars = Vec::new();
    for (name, report) in [("Unscaled", &original), ("Scaled", &scaled)] {
        if let Some(bin) = report.confidence_bins.iter().find(|b| b.lower == 0.8) {
            println!("{name}: {} letters in the band", bin.rows);
            bars.push((format!("{name} · sure"), 100. * bin.mean_confidence));
            bars.push((format!("{name} · right"), 100. * bin.accuracy));
        }
    }
    lab::bars(
        &run.join("band.svg"),
        "Test · 80–90% band · match the two rates (%)",
        &bars,
        2,
    )?;

    // With seed 42, T is about 1.38. The original group was about 85% confident but only 73% correct. After softening, the two rates are much closer. Notice the counts: letters can move between bands, so these groups contain different examples.

    // ## 🔎 5 · Follow one mistake
    // Take the twelfth test example (counting from 1 after the header). The first three guesses keep their shares of the full alphabet, so the percentages needn't add up to 100%.

    let example = 12;
    assert!(
        (1..=before.len()).contains(&example),
        "Pick a test row from 1 to {}",
        before.len()
    );
    let index = example - 1;
    fn letter(id: usize) -> char {
        (b'A' + id as u8) as char
    }
    let truth = letter(labels_and_inputs[index].0);
    let guesses = [0, 1, 2].map(|i| letter(before[index][i].class).to_string());
    lab::windows(
        &run.join("letters.svg"),
        &format!("Test row {example} · probability by rank · true {truth}"),
        guesses.each_ref().map(String::as_str),
        &[
            ("Unscaled", [0, 1, 2].map(|i| before[index][i].probability)),
            ("Scaled", [0, 1, 2].map(|i| after[index][i].probability)),
        ],
    )?;

    // **Tradeoff:** N still beats the true U, with D third. Softening takes confidence away from a wrong N, but it also takes confidence away from correct first guesses. Here all three test errors fall on average, while accuracy stays fixed.
    //
    // **Try it:** change `example` to `1` and rerun just step 5. Does the true letter gain or lose probability? What does that mean for this row's log loss?
    Ok(())
}
