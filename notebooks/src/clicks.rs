pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🖱️ 10 · Which section comes next?
    //
    // **MSNBC · 17 sections · `cargo notebooks clicks`** · [YAML](../examples/msnbc/next.yaml) · [Data and license](../examples/README.md#predict-the-next-news-section)
    //
    // ![Five recorded clicks lead to three possible news sections](../docs/assets/clicks.webp)
    //
    // Given five requests from one visitor, suggest three sections for request six. This is a **multiclass** problem: exactly one section is recorded next. Visitors can revisit a section. The log covers a single day in 1999.

    // ## 👣 1 · Stop at the fifth request
    // Try validation visitor 8. Read the path left to right. Would you pick **frontpage** or **sports**? The target stays hidden until we have a shortlist.

    use tabrivet::features::{History, Transitions};
    use tabrivet::{Config, Row, fit, metrics::ClassificationScores};
    let source = std::path::PathBuf::from("../examples/msnbc");
    let config = Config::load(&source.join("next.yaml"))?;
    let mut names = Vec::new();
    for entry in csv::Reader::from_path(source.join("sections.csv"))?.deserialize() {
        let (id, name): (usize, String) = entry?;
        assert_eq!(id, names.len());
        names.push(name);
    }
    let path = [0_u8, 0, 13, 0, 13];
    println!("{}", path.map(|i| names[i as usize].clone()).join(" → "));
    let history = History::from_events(&path)?;
    println!("{history:?}");

    // **Streak = 1** because sports immediately followed frontpage. **Last count = 2** because we saw sports twice in total. IDs are categories, so the number 13 does not imply a stronger preference than 0.

    // ## 🧮 2 · Learn a transition matrix
    // Use requests five and six, `lag1` and `next`, for each training visitor. A row of the matrix asks: given the current section, how often did each section follow? Add one to every cell before normalizing to avoid assigning zero probability.

    let mut table = Transitions::new(names.len())?;
    let mut train = csv::Reader::from_path(&config.data.train)?;
    let headers = train.headers()?.clone();
    let last = headers.iter().position(|s| s == "lag1").unwrap();
    let next = headers.iter().position(|s| s == "next").unwrap();
    for row in train.deserialize::<[usize; 10]>() {
        let row = row?;
        table.observe(row[last], row[next])?;
    }
    let matrix = table.probabilities()?;
    let sports = 13;
    println!("{:?} · current section × next section", matrix.shape());
    println!(
        "Sports → sports: {:.1}%",
        100. * matrix.row(sports)?[sports]
    );

    // ## 🧠 3 · Give the network all five requests
    // Train on 172,530 visitors. Validation chooses the epoch with lowest **log loss ↓**. A confident mistake costs more than a near tie.

    lab::settings!(config);
    println!("Counts: {:?}", config.schema.features);
    println!("Sections: {:?}", config.schema.categorical);
    let model = lab::timed("Fit + load best epoch", || fit(&config, run.join("next")))?;
    let numeric = [
        history.distinct,
        history.switches,
        history.streak,
        history.last_count,
    ]
    .map(|x| Some(x as f32));
    let choices = {
        let ids = path.map(|i| i.to_string());
        let categories = ids.each_ref().map(|s| Some(s.as_str()));
        model.top_classes(Row::new(&numeric, &categories), 3)?
    };
    let bars = choices
        .iter()
        .map(|s| (names[s.class].clone(), 100. * s.probability))
        .collect::<Vec<_>>();
    lab::bars(
        &run.join("suggestions.svg"),
        "Visitor 8 · next section probability (%)",
        &bars,
        2,
    )?;

    // The three probabilities keep their original scale. The remaining 14 sections share the rest.

    let mut valid = csv::Reader::from_path(&config.data.validation)?;
    assert_eq!(valid.headers()?, &headers);
    let example = valid.deserialize::<[usize; 10]>().nth(7).unwrap()?;
    assert_eq!(example[..5], path.map(usize::from));
    println!("Actual sixth section: {}", names[example[next]]);

    // ## 📊 4 · Score the same 37,053 visitors
    // Compute raw scores as `ln(count + 1)`. Softmax turns them into the transition probabilities from step 2. Both reports use the same log loss and the same rule for ties.

    let mut baseline = ClassificationScores::new(names.len())?;
    let mut logits = Vec::new();
    for i in 0..names.len() {
        let row = table.counts(i)?;
        logits.push(
            row.iter()
                .map(|&n| (n as f64).ln_1p() as f32)
                .collect::<Vec<_>>(),
        );
    }
    let mut valid = csv::Reader::from_path(&config.data.validation)?;
    for row in valid.deserialize::<[usize; 10]>() {
        let row = row?;
        baseline.push_logits(row[next], &logits[row[last]])?;
    }
    let rule = baseline.finish()?;
    let net = lab::timed("Score validation", || {
        model.classification_report(&config.data.validation, 256)
    })?;
    assert_eq!(rule.metrics.rows(), net.metrics.rows());
    assert_eq!(rule.metrics.rows(), 37_053);
    lab::bars(
        &run.join("loss.svg"),
        "Validation · log loss ↓",
        &[
            ("Last section", rule.metrics.score()),
            ("Network", net.metrics.score()),
        ],
        4,
    )?;

    // ## 🎯 5 · One slot or three?
    // **Top-k accuracy ↑** asks how often the true answer appears anywhere in the first k suggestions. Compare methods at the same list size. Giving one method more slots makes the task easier.

    let mut rates = Vec::new();
    for k in [1, 3] {
        for (label, report) in [("Last section", &rule), ("Network", &net)] {
            let score = report.top_k_accuracy[k - 1];
            println!("{label} @{k} · {} matches", score.hits);
            rates.push((format!("{label} @{k}"), 100. * score.accuracy));
        }
    }
    lab::bars(
        &run.join("accuracy.svg"),
        "Validation · top-k accuracy (%) ↑",
        &rates,
        2,
    )?;

    // **Try next:** Run `cargo playbook --only msnbc` to add a stronger two-section rule and compare switches with repeats. The visitor’s next action is unknown at scoring time. Use these groups only for diagnosis.
    Ok(())
}
