pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🔎 25 · Which messages should we check first?
    //
    // **Spambase · `cargo notebooks spam`** · [Classifier recipe](../examples/spam/classifier.yaml) · [Data and license](../examples/README.md#spambase) · [Interactive guide](../docs/spam.md)
    //
    // ![A magnifying lens sorts envelopes into two groups.](../docs/assets/spam.webp)
    //
    // You have time to read **one message in ten**. How much spam could you find by checking the highest scores first? A person decides what to do with each message. Nothing gets deleted.

    // ## ✉️ 1 · Can two messages look identical?
    // UCI’s Spambase records **57 measurements** instead of the text: 48 word percentages, six punctuation percentages and three summaries of capital letters. The last column is the answer: **1 spam**, **0 other mail**.
    //
    // A random row split could put the same measurements on both sides. The recipe uses files split by the whole input vector. Check the groups using the same 32-bit numbers, treating both signs of zero alike. Count each label separately inside each group.

    use std::collections::BTreeMap;
    use tabrivet::{Config, ReviewReport, fit};
    let config = Config::load("../examples/spam/classifier.yaml".as_ref())?;
    lab::settings!(config);
    let (n, spam) = {
        let groups = |path: &std::path::Path| -> anyhow::Result<_> {
            let mut file = csv::Reader::from_path(path)?;
            assert!(file.headers()?.iter().take(57).eq(&config.schema.features));
            assert_eq!(&file.headers()?[57], "spam");
            let mut counts = BTreeMap::new();
            for record in file.records() {
                let row = record?;
                let mut key = [0u32; 57];
                for (i, bits) in key.iter_mut().enumerate() {
                    let x = row[i].parse::<f32>()?;
                    *bits = if x == 0. { 0 } else { x.to_bits() };
                }
                let label = row[57].parse::<usize>()?;
                counts.entry(key).or_insert([0usize; 2])[label] += 1;
            }
            Ok(counts)
        };
        let train = groups(&config.data.train)?;
        let valid = groups(&config.data.validation)?;
        assert!(train.keys().all(|key| !valid.contains_key(key)));
        for (name, split) in [("Train", &train), ("Validation", &valid)] {
            let rows = split.values().flatten().sum::<usize>();
            let mixed = split.values().filter(|c| c[0] > 0 && c[1] > 0).count();
            println!(
                "{name} · {rows} messages · {} vectors · {mixed} with both labels",
                split.len()
            );
        }
        assert_eq!((train.len(), valid.len()), (2560, 829));
        assert_eq!(train.values().flatten().sum::<usize>(), 2871);
        (
            valid.values().flatten().sum::<usize>(),
            valid.values().map(|c| c[1]).sum::<usize>(),
        )
    };
    assert_eq!((n, spam), (875, 333));
    println!(
        "No shared vectors · {spam} spam · {} other messages in validation",
        n - spam
    );

    // **Three training pairs** have identical inputs but opposite labels. A model using only these inputs must give both messages the same score. Keep every message: each one takes time to read.

    // ## 🧠 2 · Fit once and count the mistakes
    // Validation helped choose the recipe and when to stop training. These scores describe that selection set. Save the default guesses and both probabilities in validation file order.

    let model = lab::timed("Fit spam classifier", || fit(&config, run.join("spam")))?;
    println!("Model SHA-256 · {}", model.content_sha256());
    let path = run.join("predictions.csv");
    let count = lab::timed("Predict validation", || {
        model.predict_csv(&config.data.validation, &path, 512)
    })?;
    assert_eq!(count, n as u64);

    // Read the confusion matrix by **true label first**, then **guess**. How often would the default classifier flag other mail?

    let report = model.classification_report_with_review(
        &config.data.validation,
        512,
        ReviewReport::DEFAULT_PERCENTAGES,
    )?;
    println!(
        "Other mail called spam · {} of {}",
        report.confusion_matrix[0][1],
        n - spam
    );
    println!("Spam missed · {} of {spam}", report.confusion_matrix[1][0]);

    // ## 📊 3 · Does spam rise to the top?
    // The default guesses flag **20 of 542** class-0 messages and miss **25 of 333** spam messages. For review we can ignore the guesses and sort by the score for class 1.
    //
    // **Precision** asks what share of the queue is spam. **Recall** asks what share of all spam we found. Walk down the ranking one score group at a time. **Average precision (AP) ↑** averages precision weighted by how much recall each group adds.
    //
    // Give every message the same score and there’s just one group. Its AP is the validation spam share. That’s also the precision we’d expect from random review.

    let share = spam as f64 / n as f64;
    let ap = report.average_precision.unwrap();
    lab::bars(
        &run.join("ap.svg"),
        "Validation · average precision (%) ↑",
        &[("One score", 100. * share), ("Model", 100. * ap)],
        2,
    )?;

    // **97.37% AP** beats **38.06%** for one score. Does that mean reading 10% of the mail finds 97% of the spam?

    // ## 📬 4 · Set a review budget
    // Choose `review_percent` from **1, 5, 10, 20, 50, 100** and rerun just this cell. Round down to whole messages. If the last places cut through a tie, give each tied message an equal chance. The range shows what’s possible; the bars show averages.

    let review_percent = 10u8;
    let found = {
        let budgets = &report.review.as_ref().unwrap().budgets;
        let b = budgets
            .iter()
            .find(|b| b.percent == review_percent)
            .expect("Choose 1, 5, 10, 20, 50 or 100 percent");
        let slots = b.reviewed as f64;
        println!(
            "Check {} of {n} · possible spam {}–{}",
            b.reviewed, b.min_positives, b.max_positives
        );
        println!(
            "Expected other mail in review · {:.2}",
            slots - b.expected_positives
        );
        println!(
            "Precision {:.2}% · recall {:.2}% · {:.2}× as many spam messages as random review",
            100. * b.precision.unwrap(),
            100. * b.recall.unwrap(),
            b.lift.unwrap()
        );
        [
            ("Random", slots * share),
            ("Top scores", b.expected_positives),
        ]
    };
    lab::bars(
        &run.join("review.svg"),
        &format!("Review {review_percent}% · expected spam found ↑"),
        &found,
        2,
    )?;

    // **At 10%**, the first 87 messages include **86 spam messages** and one other message. Random review would find about **33** spam messages. Even with **98.85% precision**, we found just **25.83%** of all spam.

    // ## 🔍 5 · How much reading gets us halfway?
    // Compare precision and recall at all six budgets on the same 0–100% scale. Which is the smallest budget shown that finds at least half the spam? Try that budget above, then try **50%**. How many more class-0 messages would a person read?

    let (svg, table) = {
        let review = report.review.as_ref().unwrap();
        (review.svg()?, review.table()?)
    };
    lab::save_svg(&run.join("budgets.svg"), &svg, &table)?;

    // **20%** finds **173 of 333** spam messages with **2** other messages in the queue. At **50%** we find **328**, but now read **109** other messages. Would you read 262 more messages to find another 155 spam messages?
    //
    // These messages come from a 1999 collection. Names and workplace terms can give away the source. Holding out exact vectors doesn’t tell us how well the ranking travels to a new inbox.
    Ok(())
}
