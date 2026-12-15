pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🔖 34 · Where is the second bookmark?
    //
    // **Five fictional books and UCI restaurant ratings · `cargo notebooks bookmarks`** · [Scores](../examples/shelf/bookmarks.csv) · [Recipe](../examples/restaurants/ranking.yaml) · [Data and license](../examples/README.md)
    //
    // ![A blue cat reaches toward the first of two red bookmarks.](../docs/assets/rank-map.webp)
    //
    // A reader marked two books. Both lists open with a match, and both contain exactly two matches. Which list would you prefer if you want **both** books? What if you want only the **favorite**?

    // ## 📚 1 · Score two lists without training
    // Sort the same five books by either `score` or `together`, highest first. A relevance grade above zero means a match. The reader likes **The Atom** (3) more than **Canvas** (1).

    use std::path::Path;
    use tabrivet::{Config, RankingCsv, RankingScores, fit, matrix::CsrMatrix, ranking};
    let path = Path::new("../examples/shelf/bookmarks.csv");
    println!("{}", std::fs::read_to_string(path)?);
    let mut books = Vec::new();
    for (column, label) in [("score", "Apart"), ("together", "Together")] {
        let mut csv = RankingCsv::new("visit", "relevance");
        csv.score = column;
        let report = csv.report(path, &[5])?;
        let s = report.report.at_k[0];
        println!("{label} · {} hits · first match score {}", s.hits, s.mrr);
        for (metric, score) in [("MRR", s.mrr), ("MAP", s.map), ("NDCG", s.ndcg)] {
            books.push((format!("{label} · {metric}"), score));
        }
    }
    lab::bars(&run.join("books.svg"), "One reader · top five ↑", &books, 4)?;

    // ## 🧮 2 · Give credit at every match
    // At rank 1, one of one books is a match. At rank 5, two of five are matches. Average precision **AP@5 ↑** is `(1/1 + 2/5) / 2 = 0.70`. **MAP** averages AP over eligible queries; here there is just one. MRR only sees the first match. NDCG favors putting the higher grade first.
    //
    // Keep the favorite first. Move the second match by changing `second` to 3, then 2. Rerun this cell. What is AP@3 when only one of the two matches is visible?

    {
        let second = 5;
        assert!((2..=5).contains(&second));
        let mut stream = RankingScores::new(&[1, 3, 5])?;
        for position in 1..=5 {
            let grade = if position == 1 {
                3
            } else {
                u8::from(position == second)
            };
            stream.push("16", grade, -f64::from(position))?;
        }
        for s in stream.finish()?.at_k {
            println!(
                "k = {} · AP ↑ {:.4} · reciprocal rank ↑ {:.4}",
                s.k, s.map, s.mrr
            );
        }
    }

    // ## 🕳️ 3 · Lose a book during search
    // Search returns just **The Atom** (item 0). The sparse label matrix still records **Canvas** (item 4). Precision uses the actual list length. AP divides by the smaller of the requested length and the total number of relevant books. Try returning `[0, 4]`, then an empty list.

    {
        let truth = CsrMatrix::from_triplets(1, 5, [(0, 0, 3.), (0, 4, 1.)])?;
        let found = vec![0_u32];
        let report = ranking::report_shortlists(&truth, [found], &[1, 5])?;
        for s in report.at_k {
            println!(
                "k = {} · precision ↑ {} · recall ↑ {} · AP ↑ {}",
                s.k, s.precision, s.recall, s.map
            );
        }
    }

    // ## 🍽️ 4 · Export a real ranker's scores
    // Fit one RankNet model on the 72 training diners. Export one score per validation row in **original order**. `predict_csv` keeps all 238 ratings aligned. A sorted top-ten export would lose that alignment.

    let cfg = Config::load("../examples/restaurants/ranking.yaml".as_ref())?;
    lab::settings!(cfg);
    let model = lab::timed("Fit RankNet", || fit(&cfg, run.join("dining")))?;
    let scores = run.join("scores.csv");
    let rows = model.predict_csv(&cfg.data.validation, &scores, 64)?;
    println!("Exported {rows} scores");

    // ## 🔍 5 · Read the two files together
    // Both files come from the same validation pass. `RankingCsv` checks row counts and records both file hashes. For independent files with shared, unique candidate IDs, also set `row_id` to the column name. If rows were reordered, fix the alignment before scoring.

    let cutoffs = [1, 3, 5, 10];
    let result = lab::timed("Score exported CSV", || {
        let mut csv = RankingCsv::new("diner", "rating");
        csv.scores = Some(scores.as_path());
        csv.report(&cfg.data.validation, &cutoffs)
    })?;
    let direct = model.ranking_report(&cfg.data.validation, 64, &cutoffs)?;
    assert_eq!(result.report, direct);
    println!("Labels: {}", result.input_sha256);
    println!("Scores: {}", result.scores_sha256.as_deref().unwrap());
    let mut diners = Vec::new();
    for s in &direct.at_k {
        diners.push((format!("MAP@{}", s.k), s.map));
        diners.push((format!("MRR@{}", s.k), s.mrr));
    }
    lab::bars(
        &run.join("diners.svg"),
        "Validation · 23 eligible diners ↑",
        &diners,
        5,
    )?;

    // **Your turn:** five of 28 diners have no positive rating and contribute to neither average. Why do MAP and MRR agree at one but differ at ten? Run `cargo xtask rank-map --archive`. On [Microsoft Web](../docs/rank-map.md) there is just **one** hidden visit per query. What happens at each cutoff?
    Ok(())
}
