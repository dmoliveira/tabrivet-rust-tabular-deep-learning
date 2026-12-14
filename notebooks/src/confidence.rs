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

    // ## 📊 3 · Compare on the same test letters
    // **Log loss ↓** penalizes giving very little probability to the true letter. **Brier score ↓** adds up squared probability errors across all 26 letters, then averages over rows. **Expected calibration error (ECE) ↓** compares confidence with accuracy in ten bands, weighting each absolute gap by its share of rows.
    //
    // **Accuracy ↑** counts correct first guesses. Check every shortlist size too: a better probability needn't mean a better rank.

    let original = lab::timed("Test unscaled", || {
        model.classification_report(&test, batch)
    })?;
    let scaled = lab::timed("Test scaled", || {
        model
            .temperature_scaled(&temperature)?
            .classification_report(&test, batch)
    })?;
    assert_eq!(original.top_k_accuracy, scaled.top_k_accuracy);
    assert_eq!(original.confusion_matrix, scaled.confusion_matrix);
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
            model.content_sha256(),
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

    // ## 🧭 5 · What do the other bands tell us?
    // Start with **original probabilities**. Read across from the row count. A circle (confidence) to the right of the diamond (accuracy) means the model was overconfident in that band. **Gap ↓** is the distance in percentage points.

    lab::reliability!(&run.join("before.svg"), "Test · unscaled", original)?;

    // Now use **scaled probabilities**. Look at the lowest occupied band and the highest. Which has the larger gap? Which contributes more to the overall error?

    lab::reliability!(&run.join("after.svg"), "Test · scaled", scaled)?;

    // The 20–30% band has a **26.31-point** gap but only two letters. The last band has a **0.51-point** gap on 2,581 letters. Weighting by row count, the last contributes about 25 times as much to ECE.

    // ## 🧮 6 · Check every rank in batches
    // Matching top-k counts alone could hide changes on individual rows. Compare every class ID in order. Keep just one batch of rankings in memory, including the shorter last batch. The first CSV field is the answer (A = 0 through Z = 25). Only the remaining 16 fields are inputs.

    let checked = {
        let view = model.temperature_scaled(&temperature)?;
        let mut reader = csv::Reader::from_path(&test)?;
        let mut inputs = reader
            .deserialize::<(usize, [f32; 16])>()
            .map(|r| r.map(|(_, x)| x.map(Some)));
        let mut checked = 0_usize;
        loop {
            let x = inputs.by_ref().take(batch).collect::<Result<Vec<_>, _>>()?;
            if x.is_empty() {
                break;
            }
            let rows = x.iter().map(|v| Row::new(v, &[])).collect::<Vec<_>>();
            let a = model.top_classes_batch(&rows, 26)?;
            let b = view.top_classes_batch(&rows, 26)?;
            for (left, right) in a.iter().zip(&b) {
                assert_eq!(left.len(), 26);
                assert!(
                    left.iter()
                        .map(|g| g.class)
                        .eq(right.iter().map(|g| g.class))
                );
                checked += 1;
            }
        }
        checked
    };
    assert_eq!(checked as u64, original.metrics.rows());
    println!("Same order for all 26 letters on {checked} test rows");

    // ## 🔎 7 · Follow one mistake
    // Take the twelfth test example (counting from 1 after the header). The first three guesses keep their shares of the full alphabet, so the percentages needn't add up to 100%.

    let example = 12;
    assert!(
        (1..=checked).contains(&example),
        "Pick a test row from 1 to {checked}"
    );
    fn letter(id: usize) -> char {
        (b'A' + id as u8) as char
    }
    let (truth, before, after) = {
        let (label, x) = csv::Reader::from_path(&test)?
            .deserialize::<(usize, [f32; 16])>()
            .nth(example - 1)
            .expect("missing test row")?;
        let values = x.map(Some);
        let row = Row::new(&values, &[]);
        let view = model.temperature_scaled(&temperature)?;
        (
            letter(label),
            model.top_classes(row, 3)?,
            view.top_classes(row, 3)?,
        )
    };
    let guesses = [0, 1, 2].map(|i| letter(before[i].class).to_string());
    lab::windows(
        &run.join("letters.svg"),
        &format!("Test row {example} · probability by rank · true {truth}"),
        guesses.each_ref().map(String::as_str),
        &[
            ("Unscaled", [0, 1, 2].map(|i| before[i].probability)),
            ("Scaled", [0, 1, 2].map(|i| after[i].probability)),
        ],
    )?;

    // **Tradeoff:** N still beats the true U, with D third. Softening takes confidence away from a wrong N, but it also takes confidence away from correct first guesses. Here all three test errors fall on average, while accuracy stays fixed.
    //
    // **Try it:** change `example` to `1` and rerun just step 7. Does the true letter gain or lose probability? What does that mean for this row's log loss?
    Ok(())
}
