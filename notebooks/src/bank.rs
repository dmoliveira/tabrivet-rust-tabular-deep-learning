pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # ☎️ 26 · Can we spot a subscription before the call?
    //
    // **Bank Marketing · `cargo notebooks bank`** · [Classifier recipe](../examples/bank/classifier.yaml) · [Data and license](../examples/README.md#bank-marketing) · [Interactive guide](../docs/bank.md)
    //
    // ![A telephone and a calendar beside a bank.](../docs/assets/bank.webp)
    //
    // A bank has time to review one in ten scheduled calls. Which records would you pick to find the most subscriptions? First, see what happens if you simply guess **no** every time.

    // ## 📅 1 · Stop just before the call
    // Each row is a contact. `subscribed` is **1** for a term deposit subscription and **0** otherwise. Call duration would give away information from the future. It’s absent, and `prior_calls` counts only earlier calls in this campaign.
    //
    // Keep UCI’s date order. Train on the first **24,712** contacts and validate on the next **8,238**. These are later calls, possibly to the same people. How often do we have contact history from an **earlier campaign** (`previous > 0`)?

    use tabrivet::{Config, data, fit};
    let config = Config::load("../examples/bank/classifier.yaml".as_ref())?;
    lab::settings!(config);
    fn contacts(path: &std::path::Path, name: &str) -> anyhow::Result<Vec<u8>> {
        let mut file = csv::Reader::from_path(path)?;
        let header = file.headers()?;
        assert_eq!(&header[13], "previous");
        assert_eq!(&header[15], "subscribed");
        let mut history = 0;
        let mut labels = Vec::new();
        for record in file.records() {
            let row = record?;
            if row[13].parse::<u32>()? > 0 {
                history += 1;
            }
            labels.push(row[15].parse::<u8>()?);
        }
        let total = labels.len();
        let yes = labels.iter().filter(|&&y| y == 1).count();
        println!("{name} · {history} with history out of {total} contacts");
        println!(
            "{yes} subscriptions · {:.2}%",
            100. * yes as f64 / total as f64
        );
        Ok(labels)
    }
    let train_n = contacts(&config.data.train, "Training")?.len();
    let labels = contacts(&config.data.validation, "Validation")?;
    let n = labels.len();
    assert_eq!((train_n, n), (24712, 8238));

    // Only **130** training contacts have earlier campaign history. Later, **2,145** do. The subscription rate also jumps from **4.81% to 11.07%**. We can see both changes, but one needn’t explain the other.
    //
    // Only six training rows tell us how many days ago an earlier contact happened. The recipe skips both recency fields, month and weekday. It keeps `previous` and the earlier outcome, `poutcome`.

    // ## 🏦 2 · How good is “always no”?
    // Give every contact the **training subscription rate** as its probability of yes. That’s our baseline. Its more likely answer is always no. Fit once and save the model’s answers and probabilities in validation order.

    let baseline = data::baseline(&config)?;
    let (prior_accuracy, prior_loss) = match &baseline.reference {
        data::BaselineScore::ClassPrior {
            class,
            accuracy,
            log_loss,
            ..
        } => {
            assert_eq!(*class, 0);
            (*accuracy, log_loss.unwrap())
        }
        _ => unreachable!(),
    };
    let model = lab::timed("Fit bank classifier", || fit(&config, run.join("bank")))?;
    println!("Model SHA-256 · {}", model.content_sha256());
    let path = run.join("predictions.csv");
    let count = lab::timed("Predict validation", || {
        model.predict_csv(&config.data.validation, &path, 512)
    })?;
    assert_eq!(count, n as u64);
    let predictions = csv::Reader::from_path(&path)?
        .deserialize::<(u8, [f64; 2])>()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(predictions.len(), n);

    // **Accuracy ↑** counts the share of correct guesses. Before looking at the bars, how many actual subscriptions did the model spot?

    let report = model.classification_report_with_review(
        &config.data.validation,
        512,
        &(1..=100).collect::<Vec<_>>(),
    )?;
    let yes = labels.iter().filter(|&&y| y == 1).count();
    let guessed = predictions.iter().filter(|p| p.0 == 1).count();
    let hits = report.confusion_matrix[1][1];
    println!("Model · {guessed} yes guesses · found {hits} of {yes} subscriptions");
    lab::bars(
        &run.join("accuracy.svg"),
        "Validation · accuracy (%) ↑",
        &[
            ("Training rate", 100. * prior_accuracy),
            ("Model", 100. * report.top_k_accuracy[0].accuracy),
        ],
        2,
    )?;

    // Both get **88.93%** right and miss **all 912 subscriptions**. But a 20% chance and a 2% chance both give a no guess. **Log loss ↓** rewards giving more probability to the answer that happened. A confident mistake costs more.

    lab::bars(
        &run.join("loss.svg"),
        "Validation · mean log loss ↓",
        &[
            ("Training rate", prior_loss),
            ("Model", report.metrics.score()),
        ],
        4,
    )?;

    // ## 🔎 3 · When do the numbers stop adding up?
    // The model improves log loss (**0.3683 vs 0.3798**). Does it anticipate the rise in subscriptions? Add the yes probabilities: ten chances of 10% add up to one expected subscription. Compare with the actual count in consecutive groups of calls.
    //
    // **Try it:** start with `parts = 3`, then try `2`. Rerun just this cell. What happens to the largest gap when we switch to halves? The bars show the size of the miss; the counts show its direction.

    let parts = 3usize;
    assert!((1..=4).contains(&parts), "Choose 1 to 4 groups");
    let total_expected: f64 = predictions.iter().map(|p| p.1[1]).sum();
    println!("All validation · {total_expected:.1} expected · {yes} observed");
    let mut gaps = Vec::new();
    for i in 0..parts {
        let start = n * i / parts;
        let end = n * (i + 1) / parts;
        let expected: f64 = predictions[start..end].iter().map(|p| p.1[1]).sum();
        let observed = labels[start..end].iter().filter(|&&y| y == 1).count();
        let group = format!("Group {}", i + 1);
        println!(
            "{group} · rows {}–{end} · {expected:.1} expected · {observed} observed",
            start + 1
        );
        let gap = (expected - observed as f64).abs() / (end - start) as f64;
        gaps.push((group, 100. * gap));
    }
    lab::bars(
        &run.join("gaps.svg"),
        "Validation · absolute rate gap (percentage points) ↓",
        &gaps,
        2,
    )?;

    // The middle third has **482** subscriptions against **164** expected. Across the whole period the model expects only **495**. Even with lower log loss, it underestimates the total by more than 400.

    // ## 📋 4 · What if we review only the top tenth?
    // Rank these same records by probability of yes, highest first. Round the review size down to whole contacts. Compare with picking that many at random from validation. Now we count **recorded subscriptions**, averaging over equally likely ways to break ties at the cutoff. The range shows the fewest and most we could find.
    //
    // **Try it:** change `percent` from **10** to **1**, then **100**. Rerun just this cell. Any whole percentage from 1 to 100 works. **Precision** asks what share of reviewed contacts subscribed. **Recall** asks what share of all subscriptions we found. **Lift** divides precision by the overall validation subscription rate.

    let percent = 10u8;
    let found = {
        let review = report.review.as_ref().unwrap();
        let b = review
            .budgets
            .iter()
            .find(|b| b.percent == percent)
            .expect("Choose a whole percentage from 1 to 100");
        println!("Top {percent}% · review {} of {n} contacts", b.reviewed);
        println!(
            "Possible subscriptions · {}–{}",
            b.min_positives, b.max_positives
        );
        println!(
            "Precision {:.2}% · recall {:.2}% · lift {:.2}×",
            100. * b.precision.unwrap(),
            100. * b.recall.unwrap(),
            b.lift.unwrap()
        );
        let random = b.reviewed as f64 * yes as f64 / n as f64;
        [("Random", random), ("Highest scores", b.expected_positives)]
    };
    lab::bars(
        &run.join("review.svg"),
        &format!("Review {percent}% · expected subscriptions found ↑"),
        &found,
        1,
    )?;

    // The top **823** contain **107** subscriptions versus about **91** at random. The top 1% is richer in subscriptions but finds only **17**. At 100% the order makes no difference.
    //
    // This is a look back at recorded calls. It cannot tell us whether a call caused a subscription. We used validation to choose the recipe and when to stop training, so these numbers don’t tell us how well the next campaign will go.
    Ok(())
}
