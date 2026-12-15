pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🍽️ 05 · Can we rank restaurants for new diners?
    //
    // **UCI Restaurant & consumer data · `cargo notebooks ranking`** · [RankNet recipe](../examples/restaurants/ranking.yaml)

    // ## 👥 1 · Choose the unit of generalization
    // A query contains all venues a diner rated. No diner crosses splits; venues can recur. RankNet sees preferences and venue attributes, never IDs or post-visit food and service scores.

    use std::collections::BTreeMap;
    use tabrivet::{Config, data, fit, ranking::evaluate_scores};
    let config = Config::load("../examples/restaurants/ranking.yaml".as_ref())?;
    lab::settings!(config);
    let scan = data::inspect(&config)?;
    let work = scan.ranking_pairs.expect("ranking recipe");
    println!(
        "{} ratings · {} diners · {} comparisons per epoch",
        scan.inputs.train.rows, work.queries, work.pairs_per_epoch
    );

    // ## 🔎 2 · Which two venues does the network compare?
    // Edit **epoch** and **update** (both start at 1). Try update 72 in the last, shorter block. CSV row IDs start at 0 after the header. A preference compares two different grades from the **same** diner.

    let (epoch, update) = (1, 1);
    let view = scan.preview_query(&config, epoch, update)?;
    let n = view.grades.len();
    let ties = n * (n - 1) / 2 - view.unequal_pairs;
    println!(
        "{} · {n} venues · {ties} ties · {} comparisons",
        view.group,
        view.pairs.len()
    );
    println!(
        "{} rows in this block · grades from row {}: {:?}",
        view.block_rows, view.first_row, view.grades
    );
    let identical = view.input_differences.iter().filter(|&&d| d == 0).count();
    println!("{identical} comparisons have matching inputs despite different ratings");
    for (&[higher, lower], differences) in view.pairs.iter().zip(&view.input_differences).take(5) {
        let grade = |id: u64| view.grades[(id - view.first_row) as usize];
        println!(
            "Row {higher} ({}) beats row {lower} ({}) · {differences} inputs differ",
            grade(higher),
            grade(lower)
        );
    }

    // ## 🧠 3 · Fit one update per diner
    // With seed 42 the first diner has eight ratings. Of 28 possible pairs, 11 are ties. The network sees the remaining 17 together. In pair 1 all eight inputs match, so the model has no way to prefer one venue. Compare pair 5.

    let model = lab::timed("Fit RankNet", || fit(&config, run.join("restaurants")))?;
    let neural = model.evaluate(&config.data.validation, 64)?;
    println!("{} validation ratings", neural.rows());

    // ## 🧮 4 · Build a simple competitor
    // Predict each venue’s average **training** rating. Fall back to the global training mean when the venue is new. The first three columns are diner, venue and relevance (0–2).

    let mut venues = BTreeMap::<String, (u32, u32)>::new();
    let mut total = 0u32;
    let mut n = 0u32;
    for record in csv::Reader::from_path(&config.data.train)?.records() {
        let row = record?;
        let grade = row[2].parse::<u32>()?;
        let stats = venues.entry(row[1].to_owned()).or_default();
        stats.0 += grade;
        stats.1 += 1;
        total += grade;
        n += 1;
    }
    println!("{n} ratings · {} venues", venues.len());

    // ## 🍜 5 · Inspect three results per diner
    // Each row keeps its venue ID. Scores are only comparable within one query. Five validation groups have no positive ratings; both metrics exclude them.

    let ranked = run.join("ranked.csv");
    model.recommend_csv(&config.data.validation, &ranked, 64, "diner", "venue", 3)?;
    for line in std::fs::read_to_string(&ranked)?.lines().take(4) {
        println!("{line}");
    }

    // ## 📊 6 · Freeze the recipe, then compare against two baselines
    // First give every venue the same score. Stable ties reproduce the input order (ascending venue ID). Then try the venue mean. All methods see the same candidates.
    //
    // **NDCG@10 ↑** rewards highly rated venues near the top. Higher is better; 1 is ideal. TabRivet minimizes `score()`, which returns `1 − NDCG@10`.

    let test = config.data.validation.with_file_name("test.csv");
    let held_out = model.evaluate(&test, 64)?;
    let mut comparison = Vec::new();
    for (path, metrics) in [(&config.data.validation, &neural), (&test, &held_out)] {
        let mut scores = Vec::new();
        for record in csv::Reader::from_path(path)?.records() {
            let row = record?;
            let (sum, count) = venues.get(&row[1]).copied().unwrap_or((total, n));
            scores.push((
                row[0].to_owned(),
                row[2].parse::<u8>()?,
                sum as f32 / count as f32,
            ));
        }
        let unchanged = evaluate_scores(scores.iter().map(|(key, grade, _)| (key, *grade, 0.)))?;
        let averages = evaluate_scores(scores)?;
        assert_eq!(metrics.rows(), averages.rows());
        comparison.push([
            ("Input order", 1. - unchanged.score()),
            ("Venue mean", 1. - averages.score()),
            ("RankNet", 1. - metrics.score()),
        ]);
    }
    for (method, score) in &comparison[0] {
        println!("Validation · {method:12} NDCG@10 ↑ {score:.4}");
    }
    lab::bars(
        &run.join("ranking.svg"),
        "Test · NDCG@10 ↑",
        &comparison[1],
        4,
    )?;

    // **Discuss:** on the test split, RankNet barely changes mean NDCG compared with venue ID order. Only 26 diners had a positive rating. This measures re-ranking of rated venues; it cannot tell us whether showing different venues would improve satisfaction.
    Ok(())
}
