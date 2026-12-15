pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🍽️ 05 · Can we rank restaurants for new diners?
    //
    // **UCI Restaurant & consumer data · `cargo notebooks ranking`** · [RankNet recipe](../examples/restaurants/ranking.yaml) · [Grid](../examples/restaurants/weighting.yaml) · [Three datasets](../docs/rank-weighting.md)
    //
    // ![A red clock moves ahead of the other items on a shelf.](../docs/assets/rank-weighting.webp)

    // ## 👥 1 · Choose the unit of generalization
    // A query contains all venues a diner rated. No diner crosses splits; venues can recur. RankNet sees preferences and venue attributes, never IDs or post-visit food and service scores.

    use std::collections::BTreeMap;
    use tabrivet::{
        Backend, Config, Grid, Predictor, RankWeighting, data,
        ranking::{evaluate_scores, ranknet_pairs},
        tune,
    };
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

    // ## ⚖️ 3 · How much does one comparison count?
    // With seed 42 the first diner has eight ratings. Of 28 possible pairs, 11 are ties. In pair 1 all eight inputs match, so the model has no way to prefer one venue. Compare pair 5.
    //
    // **Uniform** gives all 17 pairs equal weight. **Swap** asks how far NDCG@10 would move if the two venues traded places. Start with tied scores, then change `last_score` to `1.0` to move the last venue to the front. These are hypothetical scores, not a training trace.

    let last_score = 0.0_f32;
    let mut order = vec![0.; view.grades.len()];
    *order.last_mut().unwrap() = last_score;
    let weighted = ranknet_pairs(
        &view.grades,
        &order,
        view.pair_seed,
        RankWeighting::NdcgAt10,
    )?;
    let mut shares = vec![(
        "Uniform · each".to_owned(),
        100. / weighted.pairs.len() as f64,
    )];
    for pair in weighted.pairs.iter().take(17) {
        let higher = view.first_row + pair.higher as u64;
        let lower = view.first_row + pair.lower as u64;
        shares.push((format!("{higher} → {lower}"), 100. * pair.weight));
    }
    lab::bars(
        &run.join("shares.svg"),
        "Pair weights (%) · up to 17 swaps",
        &shares,
        2,
    )?;

    // ## 🌱 4 · Fit both rules with the same three seeds
    // Use the same seeds (42, 7 and 123) for both rules. Each network makes one update per training diner per epoch. **NDCG@10 ↑** rewards highly rated venues near the top. Higher is better; 1 is ideal. Convert the tuning loss back with `1 − mean_score`.

    let grid = Grid::load("../examples/restaurants/weighting.yaml".as_ref())?;
    let result = lab::timed("Fit six networks", || {
        tune(&config, &grid, run.join("grid"))
    })?;
    let mut means = Vec::new();
    for trial in &result.leaderboard {
        let rule = match trial.training.rank_weighting {
            RankWeighting::Uniform => "Uniform",
            RankWeighting::NdcgAt10 => "Swap",
        };
        means.push((rule, 1. - trial.mean_score));
        for fit in &trial.runs {
            println!(
                "{rule:7} · seed {:3} · validation NDCG@10 ↑ {:.6}",
                fit.seed,
                1. - fit.score
            );
        }
    }
    lab::bars(
        &run.join("weighting.svg"),
        "Mean validation NDCG@10 ↑",
        &means,
        6,
    )?;

    // ## 🏁 5 · Lock the choice
    // At seed 42 alone, Swap wins. Across the three seeds, Uniform wins **0.865800 to 0.855176**. Use the first seed of the winning rule. Never choose a seed by looking at the test ratings.

    let model = Predictor::load(&result.selected_model, Backend::Cpu)?;
    let neural = model.evaluate(&config.data.validation, 64)?;
    println!("{} · {} validation ratings", means[0].0, neural.rows());

    // ## 🧮 6 · Build a simple competitor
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

    // ## 🍜 7 · Inspect three results per diner
    // Each row keeps its venue ID. Scores are only comparable within one query. Five validation groups have no positive ratings; both metrics exclude them.

    let ranked = run.join("ranked.csv");
    model.recommend_csv(&config.data.validation, &ranked, 64, "diner", "venue", 3)?;
    for line in std::fs::read_to_string(&ranked)?.lines().take(4) {
        println!("{line}");
    }

    // ## 📊 8 · Compare against two baselines
    // First give every venue the same score. Stable ties reproduce the input order (ascending venue ID). Then try the venue mean. All methods see the same candidates.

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
    //
    // Run `cargo xtask rank-weighting --archive` in the repository root. In [the three-dataset comparison](../docs/rank-weighting.md), which rule won validation for Retail? Did all three seeds improve on test?
    Ok(())
}
