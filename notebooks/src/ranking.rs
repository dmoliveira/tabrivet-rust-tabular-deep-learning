pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 05 · Can we rank restaurants for new diners?
    //
    // **UCI Restaurant & consumer data · grouped ranking** · Use the Rust kernel in `notebooks/` or `cargo notebooks ranking`. Re-run setup before refitting.

    // ## Choose the unit of generalization
    // A query contains all venues a diner rated. No diner crosses splits; venues can recur. RankNet sees preferences and venue attributes, never IDs or post-visit food and service scores.

    use std::collections::BTreeMap;
    use tabrivet::{Config, fit, ranking::evaluate_scores};
    let config = Config::load("../examples/restaurants/ranking.yaml".as_ref())?;
    let model = fit(&config, run.join("restaurants"))?;
    let neural = model.evaluate(&config.data.validation, 64)?;
    println!("{neural:?}");

    // ## Build a simple competitor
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

    // ## Compare the same candidates and tie rules
    // Use validation ratings only to compute the metric. Higher NDCG@10 rewards putting higher grades first. The library minimizes `1 − NDCG@10` when selecting an epoch.

    let mut scores = Vec::new();
    for record in csv::Reader::from_path(&config.data.validation)?.records() {
        let row = record?;
        let (sum, count) = venues.get(&row[1]).copied().unwrap_or((total, n));
        scores.push((
            row[0].to_owned(),
            row[2].parse::<u8>()?,
            sum as f32 / count as f32,
        ));
    }
    let baseline = evaluate_scores(scores)?;
    assert_eq!(neural.rows(), baseline.rows());
    println!(
        "NDCG@10 · venue mean {:.4} · RankNet {:.4}",
        1. - baseline.score(),
        1. - neural.score()
    );

    // ## Inspect three results per diner
    // Each row keeps its venue ID. Scores are only comparable within one query. Five validation groups have no positive ratings; both metrics exclude them.

    let ranked = run.join("ranked.csv");
    model.recommend_csv(&config.data.validation, &ranked, 64, "diner", "venue", 3)?;
    for line in std::fs::read_to_string(&ranked)?.lines().take(4) {
        println!("{line}");
    }

    // **Discuss:** this evaluates re-ranking among rated venues. The table tells us nothing about unrated options or what would have happened if we had shown a different list.
    Ok(())
}
