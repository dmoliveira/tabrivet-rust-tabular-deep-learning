pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🗞️ 29 · A robot joins the band. Who gets the story?
    //
    // **Invented headlines · `cargo notebooks headlines`** · Play editor with 16 made-up stories. Everything runs offline. The optional large UCI News study is separate.

    // ## ✂️ 1 · Pick a desk
    // Give each desk three training stories. The first desk is number 0. Keep one extra story per desk for validation, in the same order.

    use tabrivet::features::{BinaryVocabulary, VocabularyLimits};
    use tabrivet::matrix::classifier::{Architecture, Classifier, Config};
    let desks = ["business", "entertainment", "health", "technology"];
    let train = [
        "Bakery sales double",
        "Cake sales boost profit",
        "Bakery shares profit",
        "Band takes stage",
        "Moon musical fills stage",
        "Band scores musical",
        "Nurses study sleep",
        "Sleep clinic opens",
        "Clinic hires nurses",
        "Robot runs code",
        "New chip speeds code",
        "Robot builds chip",
    ];
    let y = [0usize, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let valid = [
        "Bakery reports profit as sales soar",
        "Robot joins band on stage",
        "Nurses launch sleep clinic",
        "Robot tests chip code",
    ];
    let targets = [0usize, 1, 2, 3];
    for (desk, story) in desks.into_iter().zip(valid) {
        println!("{desk:14} · {story}");
    }

    // ## 🔡 2 · Give each word a switch
    // Lowercase each headline and take runs of letters and digits. Keep words seen in at least **two training stories**, then freeze the column order. Validation and your edits can’t add words.
    //
    // In a **binary** row, a known word switches on once. Word order and repetitions disappear. Unknown words have no switch. Sparse storage (CSR) skips the zeros.

    let limits = VocabularyLimits {
        max_terms: 128,
        max_token_bytes: 64,
        max_document_bytes: 512,
    };
    let budget = 1usize << 20; // 1 MiB per call
    let vocab = BinaryVocabulary::fit(train, 2, limits)?;
    let words: Vec<String> = vocab.terms().map(str::to_owned).collect();
    println!("Columns from 0: {}", words.join(", "));
    let x = vocab.transform(train, budget)?;
    let check = vocab.transform(valid, budget)?;

    // Predict the three rows before running. Does shouting **ROBOT** twice help? What if the editor knows none of the words?

    let probes = ["Robot", "ROBOT, robot! Zoodle", "Zoodle"];
    let rows = vocab.transform(probes, budget)?;
    for (i, text) in probes.iter().enumerate() {
        println!("{text:22} → (column, value) {:?}", rows.row(i)?);
    }
    assert_eq!(rows.row(0)?, rows.row(1)?);
    assert!(rows.row(2)?.is_empty());

    // ## 🧠 3 · Try two readers
    // Logistic regression adds word scores for each desk. The neural net mixes the same active words in **32 hidden units**. Each keeps positive values and clips negatives to zero (ReLU). The next layer uses those 32 numbers to score the desks.
    //
    // Both use seed 42. Each keeps the pass with the lowest validation log loss ↓, which penalizes confident mistakes. These four stories helped select the models, so they cannot tell us how well either reads real news.

    let (linear, net) = {
        let fit = |name, architecture| {
            let mut cfg = Config::new(architecture, desks.len());
            cfg.seed = 42;
            println!(
                "{name} · {} passes · AdaGrad rate {} · seed {}",
                cfg.epochs, cfg.learning_rate, cfg.seed
            );
            lab::timed(name, || cfg.fit((&x, &y), (&check, &targets), budget))
        };
        (
            fit("Logistic", Architecture::Logistic)?,
            fit("ReLU 32", Architecture::Relu { hidden: 32 })?,
        )
    };
    for (name, fit) in [("Logistic", &linear), ("ReLU 32", &net)] {
        let best = fit.history[fit.best_epoch - 1];
        println!(
            "{name} · pass {} · loss {:.3}",
            best.epoch, best.validation_loss
        );
    }

    // ## 📊 4 · Which story gives both readers pause?
    // Each row shows the probability given to **that story’s assigned desk**. Equal guesses give 25% each. Compare the two models on the concert story: which word also points to technology?

    let a = linear.model.predict_proba(&check, budget)?;
    let b = net.model.predict_proba(&check, budget)?;
    let mut scores = Vec::new();
    for (i, desk) in targets.into_iter().enumerate() {
        let p = [0.25, f64::from(a.row(i)?[desk]), f64::from(b.row(i)?[desk])];
        scores.push((desks[desk], p));
    }
    lab::windows(
        &run.join("validation.svg"),
        "Validation · probability of assigned desk ↑",
        ["Equal", "Logistic", "ReLU 32"],
        &scores,
    )?;

    // ## 🎸 5 · Rewrite the headline
    // Both readers gave the concert story their lowest probability for its assigned desk. Take away **on stage**. Only **stage** had a switch. Will entertainment still beat technology?
    //
    // Edit `headline` and rerun just this cell. Put **on stage** back to recover the chart’s ReLU score. Then try **Zoodle** alone. With no known words, the network still has learned starting scores (biases).
    //
    // The **embedding** is the 32 hidden values before the final layer. Watch the first six change. Unlike the four probabilities, they need not sum to one.

    let headline = "Robot joins band";
    let query = vocab.transform([headline], budget)?;
    print!("Known words:");
    for &(column, _) in query.row(0)? {
        print!(" {}", words[column as usize]);
    }
    println!();
    let embedding = net.model.embed(&query, budget)?;
    println!("First 6 of 32: {:.3?}", &embedding.row(0)?[..6]);
    let prediction = net.model.predict_proba(&query, budget)?;
    for (desk, p) in desks.into_iter().zip(prediction.row(0)?) {
        println!("{desk:14} {:5.1}%", 100. * p);
    }

    // ## 💾 6 · Can we get the same answer tomorrow?
    // Save both readers with their ordered words and desks. Reload the neural net, rebuild the switches with the same rules and check every probability bit for the edited story. To save again, rerun the output-folder cell first.

    let labels = desks.map(String::from);
    for (name, fit) in [("logistic", &linear), ("relu32", &net)] {
        let dir = run.join(name);
        std::fs::create_dir(&dir)?;
        fit.model
            .save(&dir.join("best.safetensors"), &words, &labels)?;
    }
    let saved = Classifier::load(&run.join("relu32/best.safetensors"), budget)?;
    assert_eq!(saved.labels, labels);
    assert_eq!(saved.features, words);
    let restored = BinaryVocabulary::from_terms(saved.features.clone(), limits)?;
    let again = restored.transform([headline], budget)?;
    let replay = saved.model.predict_proba(&again, budget)?;
    for i in 0..desks.len() {
        assert_eq!(prediction.row(0)?[i].to_bits(), replay.row(0)?[i].to_bits());
    }
    println!("✅ Same desks, same words, four identical probabilities.");
    Ok(())
}
