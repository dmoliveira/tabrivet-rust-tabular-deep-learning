pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🍲 30 · Can a movie review teach us about soup?
    //
    // **Invented reviews · `cargo notebooks reviews`** · A comedy **delights**. Does that help a reader recognize **delightful** soup? Give two logistic models the same reviews and change what they can see.

    // ## 🎬 1 · Start with products and movies
    // Each topic gets eight positive and eight negative training reviews. Reserve four more per topic for validation. Class 0 means **negative**, class 1 **positive**.

    use tabrivet::features::{BinaryVocabulary, TextFeatures, VocabularyLimits};
    use tabrivet::matrix::classifier::{Architecture, Classifier, Config};
    fn reviews(file: &str, labels: &[String]) -> anyhow::Result<(Vec<String>, Vec<usize>)> {
        let path = std::path::Path::new("../examples/reviews").join(file);
        let mut reader = csv::Reader::from_path(path)?;
        let mut texts = Vec::new();
        let mut targets = Vec::new();
        for row in reader.deserialize::<(String, String)>() {
            let (label, text) = row?;
            let class = labels.iter().position(|s| s == &label);
            targets.push(class.ok_or_else(|| anyhow::anyhow!("unknown label: {label}"))?);
            texts.push(text);
        }
        Ok((texts, targets))
    }
    let labels = ["negative", "positive"].map(String::from);
    let (train, y) = reviews("train.csv", &labels)?;
    let (valid, targets) = reviews("validation.csv", &labels)?;
    println!("{} train · {} validation", train.len(), valid.len());
    for i in [0, 1, 16, 17] {
        println!("{} · {}", labels[y[i]], train[i]);
    }

    // ## 🔡 2 · Find a familiar piece
    // Keep every word seen in at least one training review. The second reader also keeps three-character windows inside each word. In `^cat$` they are `~^ca`, `~cat`, `~at$`. The ends matter; `~` marks a triple.
    //
    // Each known feature switches on once per review. Freeze both vocabularies now. Which switches survive the change from **delights** to **delightful**?

    let limits = VocabularyLimits::default();
    let budget = 1usize << 20; // 1 MiB per matrix or model call
    let words = TextFeatures::Words.fit(&train, 1, limits)?;
    let triples = TextFeatures::WordsAndTrigrams.fit(&train, 1, limits)?;
    let probes = ["delights", "delightful", "disappointing"];
    for vocab in [&words, &triples] {
        let terms: Vec<_> = vocab.terms().collect();
        let rows = vocab.transform(probes, budget)?;
        println!("{} columns", terms.len());
        for (i, text) in probes.iter().enumerate() {
            let active: Vec<_> = rows
                .row(i)?
                .iter()
                .map(|&(j, _)| terms[j as usize])
                .collect();
            println!("{text:14} → {active:?}");
        }
    }

    // ## 🧪 3 · Count reviews with a match
    // **Coverage** counts validation rows with at least one known feature. Even an unrelated spelling match counts. An empty row still gets a prediction from the model’s learned starting scores (biases).
    //
    // Each model keeps the pass with the lowest validation log loss ↓. Those eight reviews helped select the checkpoints. Neither they nor our six handpicked restaurant examples measure performance on future reviews.

    let cfg = Config {
        architecture: Architecture::Logistic,
        classes: labels.len(),
        epochs: 12,
        learning_rate: 0.10,
        active_inputs: 9, // Only used for hidden layers
        seed: 42,
    };
    println!(
        "Logistic · {} passes · AdaGrad {} · seed {}",
        cfg.epochs, cfg.learning_rate, cfg.seed
    );
    let (word_model, triple_model) = {
        let fit = |name: &str, vocab: &BinaryVocabulary| -> anyhow::Result<Classifier> {
            let x = vocab.transform(&train, budget)?;
            let check = vocab.transform(&valid, budget)?;
            let covered = check.row_lengths().filter(|&n| n > 0).count();
            let result = lab::timed(name, || cfg.fit((&x, &y), (&check, &targets), budget))?;
            let best = result.history[result.best_epoch - 1];
            println!(
                "{name} · validation coverage {covered}/{} · pass {} · loss {:.3}",
                valid.len(),
                best.epoch,
                best.validation_loss
            );
            Ok(result.model)
        };
        (fit("Words", &words)?, fit("Words + triples", &triples)?)
    };

    // ## 🥟 4 · Take both readers to dinner
    // The signs beside the dishes are our labels. Every bar shows **P(positive)**, even for a negative review. Half is an even split. Compare the soup pair first, then the noodles. Which pair needs spelling clues?

    let (dinner, assigned) = reviews("new.csv", &labels)?;
    let plain = words.transform(&dinner, budget)?;
    let rich = triples.transform(&dinner, budget)?;
    assert!(plain.row(0)?.is_empty() && plain.row(1)?.is_empty());
    assert!(!rich.row(0)?.is_empty() && !rich.row(1)?.is_empty());
    let pa = word_model.predict_proba(&plain, budget)?;
    let pb = triple_model.predict_proba(&rich, budget)?;
    let dishes = ["Soup", "Noodles", "Dumplings"];
    let mut chart = Vec::new();
    for (i, text) in dinner.iter().enumerate() {
        let tag = format!("{} {}", dishes[i / 2], ["−", "+"][assigned[i]]);
        println!("{tag:12} · {text}");
        chart.push((
            tag,
            [0.5, f64::from(pa.row(i)?[1]), f64::from(pb.row(i)?[1])],
        ));
    }
    lab::windows(
        &run.join("dinner.svg"),
        "Restaurant reviews · P(positive)",
        ["Half", "Words", "+ triples"],
        &chart
            .iter()
            .map(|(tag, p)| (tag.as_str(), *p))
            .collect::<Vec<_>>(),
    )?;

    // Both soups get **50.37%** from words alone: neither row has a switch. The second reader can use `~lig` from **delights** and `~app` from **disappoints**. But both readers lean positive on **Fast service but awful dumplings**. Which word might be tipping the balance?

    // ## 🔍 5 · What did “slow” cost?
    // For each active **word**, rerun the word model without that column. The exact effect is **original probability − probability without the word**, in percentage points. A plus sign supports the class named on that line. A word that helps **negative** hurts **positive** by the same amount, up to rounding.
    //
    // In the richer model, masking one triple leaves the other pieces and any whole-word switch intact. To edit that model’s input, transform the rewritten text again.

    let review = "Slow service but excellent dumplings";
    let query = words.transform([review], budget)?;
    let cost = word_model.shape().ablation_cost(query.row(0)?.len())?;
    let columns: Vec<String> = words.terms().map(str::to_owned).collect();
    println!("{review}");
    for (class, label) in labels.iter().enumerate() {
        let base = word_model.ablate_row(&query, 0, class, cost, |e| {
            println!(
                "{label} · without {:10} {:5.1}% · effect {:+6.2} pp",
                columns[e.feature],
                100. * e.masked,
                100. * e.difference
            );
            Ok(())
        })?;
        println!("Original P({label}) = {:.1}%", 100. * base);
    }
    let edited = triples.transform([review], budget)?;
    let prediction = triple_model.predict_proba(&edited, budget)?;
    println!(
        "Words + triples · P(positive) = {:.1}%",
        100. * prediction.row(0)?[1]
    );

    // **Slow** adds 21.38 points to P(negative) and takes 21.38 from P(positive). Change `review` to **Fast service but awful dumplings** and rerun just the cell above. Does removing **fast** bring P(positive) below half? Try repeating **awful**. It still has only one switch.

    // ## 💾 6 · Replay dinner
    // Save both checkpoints with their ordered columns and labels. Reload the richer reader. Its `~` columns tell the restored vocabulary to extract triples again. Check both probabilities for every dish, bit for bit.

    for (name, model, vocab) in [
        ("words", &word_model, &words),
        ("triples", &triple_model, &triples),
    ] {
        let dir = run.join(name);
        std::fs::create_dir(&dir)?;
        let terms: Vec<String> = vocab.terms().map(str::to_owned).collect();
        model.save(&dir.join("best.safetensors"), &terms, &labels)?;
    }
    let saved = Classifier::load(&run.join("triples/best.safetensors"), budget)?;
    assert_eq!(saved.labels, labels);
    assert!(
        triples
            .terms()
            .eq(saved.features.iter().map(String::as_str))
    );
    let restored = BinaryVocabulary::from_terms(saved.features.clone(), limits)?;
    let again = restored.transform(&dinner, budget)?;
    let replay = saved.model.predict_proba(&again, budget)?;
    for i in 0..dinner.len() {
        for j in 0..labels.len() {
            assert_eq!(pb.row(i)?[j].to_bits(), replay.row(i)?[j].to_bits());
        }
    }
    println!(
        "✅ Identical probabilities for all {} reviews.",
        dinner.len()
    );
    Ok(())
}
