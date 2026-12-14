pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🫖 15 · How many links should each product keep?
    //
    // **Online Retail · 128 products · `cargo notebooks links`** · [Data](../examples/README.md#recommend-products-from-earlier-purchases) · [RankNet YAML](../examples/retail/ranking.yaml)
    //
    // ![Five products before and after trimming links. The teapot stays linked to the cup but loses its link to the scales.](../docs/assets/graph-sweep.webp)
    //
    // Which graph finds the largest share of a buyer’s purchases in **up to 50 suggestions**? Which puts purchases earliest in the **first ten**? Predict whether the same graph wins both.

    // ## 🧩 1 · Can two second places win?
    // A shopper bought a teapot and a cup. Each row below lists one product’s links as `(ID, points)`. The scales (ID 3) score three points from each row. On the first row they tie with ID 4. Who wins if we keep two links per row? Just one?

    use tabrivet::matrix::CsrMatrix;
    {
        let toy = CsrMatrix::from_sorted_rows(
            6,
            [vec![(2, 5.), (3, 3.), (4, 3.)], vec![(3, 3.), (5, 4.)]],
        )?;
        let shopper = CsrMatrix::from_sorted_rows(2, [[(0, 1.), (1, 1.)]])?;
        let two = toy.top_k(2, 256)?;
        let one = two.top_k(1, 256)?;
        assert_eq!(one, toy.top_k(1, 256)?);
        for (graph, expected) in [(two, (3, 6.)), (one, (2, 5.))] {
            let scores = shopper.mul_sparse_top_k(&graph, 1, 256)?;
            assert_eq!(scores.row(0)?, [expected]);
            println!(
                "Teapot links: {:?} → winner: {:?}",
                graph.row(0)?,
                scores.row(0)?
            );
        }
    }

    // `top_k` keeps positive weights unchanged and breaks ties by smaller ID. With two links, **3 + 3 beats 5**. With one, the scales disappear and ID 2 wins. We can trim the previous graph, but we must add up the shopper’s scores again.

    // ## 🗓️ 2 · Freeze history on 1 August 2011
    // The catalog uses descriptions known before April. Count each product once per purchase day. Use purchases before August to make suggestions and August–September purchases to check them. Repeat purchases count. Leave the test months untouched.

    use tabrivet::baskets::{PurchaseLog, Split};
    use tabrivet::{Config, features::Tfidf, fit, ranking::report_recommendations};
    let data = std::path::PathBuf::from("../examples/retail");
    let mut names = Vec::new();
    for entry in csv::Reader::from_path(data.join("catalog.csv"))?.deserialize() {
        let (id, name): (usize, String) = entry?;
        assert_eq!(id, names.len());
        names.push(name);
    }
    let events = csv::Reader::from_path(data.join("events.csv"))?
        .deserialize::<(u32, u64, usize)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text, events)?;
    let window = 243_u32..304;
    let limits: [usize; 5] = [50, 20, 10, 5, 1];
    let budget: usize = 64 << 20;
    println!(
        "{} products · {limits:?} links · 64 MiB per sparse output",
        names.len()
    );

    // ## ✂️ 3 · Build two graphs, then trim each one
    // - **Votes:** each buyer splits one vote among the other products they bought. Average over buyers who could vote for that source product.
    // - **Cosine:** count shared buyers relative to the size of the two buyer groups.
    //
    // Weight links by how many days the shopper bought the source product. Keep up to 50 results per shopper even when each product has just one link. We keep ten pools in memory here so that the last cell can reuse them.

    let mut pools = Vec::new();
    let mut recall = Vec::new();
    let mut early = Vec::new();
    {
        let (past, labels) = log.window(window.clone())?;
        let history = past.history();
        let mut file = csv::Writer::from_path(run.join("links.csv"))?;
        file.write_record([
            "method",
            "links",
            "graph_bytes",
            "recall_at_50",
            "raw_ndcg_at_10",
            "raw_distinct_at_10",
        ])?;
        println!("Method  Links   Graph bytes ↓   Distinct@10");
        assert!(limits.windows(2).all(|w| w[0] > w[1]));
        for name in ["Votes", "Cosine"] {
            let mut graph = if name == "Votes" {
                history.peer_votes(limits[0], budget)?
            } else {
                history.presence_neighbors(limits[0], 1, budget)?
            };
            for k in limits {
                if k < limits[0] {
                    graph = graph.top_k(k, budget)?;
                }
                let pool = history.mul_sparse_top_k(&graph, 50, budget)?;
                let stats = report_recommendations(&labels, pool.ranked_columns(), &[10, 50])?;
                let found = stats.ranking.at_k[1].recall;
                let ndcg = stats.ranking.at_k[0].ndcg;
                let distinct = stats.exposure[0].distinct_items;
                let bytes = graph.summary().sparse_bytes;
                println!("{name:6} {k:6} {bytes:15} {distinct:13}");
                file.serialize((name, k, bytes, found, ndcg, distinct))?;
                recall.push((format!("{name} {k}"), 100. * found));
                early.push((format!("{name} {k}"), ndcg));
                pools.push((name.to_string(), k, pool, ndcg, distinct));
            }
        }
        file.flush()?;
    }

    // **Graph bytes ↓** measure sparse storage for that graph alone. **Distinct@10** counts different products shown anywhere in shoppers’ first ten slots. Showing more products need not put purchases earlier.

    // ## 🔎 4 · Which pool finds the most?
    // **Recall@50 ↑** measures the share of each returning buyer’s purchased products in the pool, then averages across buyers. Each buyer counts equally, even if they bought just one product.

    lab::bars(
        &run.join("recall.svg"),
        "Validation · recall@50 (%) ↑ · links per product",
        &recall,
        2,
    )?;

    // **Peer votes find the most at 50 links (70.84%)**. Cosine peaks at 20 (67.30%). More links can push a purchase out of the first 50 as competing products gain points.

    // ## 🥇 5 · What if we show the graph’s first ten?
    // **NDCG@10 ↑** gives more credit for a purchase at position 1 than at position 10. Raw means we use the graph scores directly. Find the tallest bar for each method.

    lab::bars(
        &run.join("early.svg"),
        "Validation · raw NDCG@10 ↑ · links per product",
        &early,
        4,
    )?;

    // **Both peak at 5 links:** **0.3180** for votes, **0.3112** for cosine. With votes, dropping from 50 to 5 links improves the first ten but cuts recall from 70.84% to 55.49%. Can we keep the wider pool and change its order?

    // ## 🧠 6 · Fit one RankNet on the full catalog
    // Train on two earlier windows, April–May and June–July. August–September selects the epoch and scores our choices. These are **validation results**. Both graphs get the same fitted network.

    log.write_csv(&run.join("train.csv"), &[121..182, 182..243], Split::Train)?;
    log.write_csv(
        &run.join("validation.csv"),
        std::slice::from_ref(&window),
        Split::Evaluate,
    )?;
    let recipe = run.join("ranking.yaml");
    std::fs::copy(data.join("ranking.yaml"), &recipe)?;
    let config = Config::load(&recipe)?;
    lab::settings!(config);
    let model = lab::timed("Fit + load best epoch", || fit(&config, run.join("ranker")))?;

    // ## 🔟 7 · Let RankNet reorder each pool
    // Start at **50**. Then change `choice` to **5** and rerun just this section. RankNet can move a purchase up, but it cannot recover one missing from the pool.

    let choice: usize = 50;
    assert!(limits.contains(&choice));
    let mut display = Vec::new();
    {
        let (past, labels) = log.window(window.clone())?;
        past.co_purchase_cosines()?;
        let mut file = csv::Writer::from_path(run.join(format!("display-{choice}.csv")))?;
        file.write_record(["method", "links", "order", "ndcg_at_10", "distinct_at_10"])?;
        for (name, k, pool, raw, shown) in &pools {
            if *k != choice {
                continue;
            }
            let lists = lab::timed(&format!("Rerank · {name}"), || {
                past.rerank(&model, Some(pool), 128, 10)
            })?;
            let stats = report_recommendations(&labels, lists, &[10])?;
            let ndcg = stats.ranking.at_k[0].ndcg;
            let distinct = stats.exposure[0].distinct_items;
            file.serialize((name, k, "raw", raw, shown))?;
            file.serialize((name, k, "RankNet", ndcg, distinct))?;
            display.push((format!("{name} raw"), *raw));
            display.push((format!("{name} RankNet"), ndcg));
            println!("{name} · distinct@10: {shown} → {distinct}");
        }
        file.flush()?;
    }
    lab::bars(
        &run.join(format!("display-{choice}.svg")),
        &format!("Validation · NDCG@10 ↑ · {choice} links per product"),
        &display,
        4,
    )?;

    // **Your call:** compare `display-50.csv` and `display-5.csv` alongside `links.csv` (recall as a fraction). Which graph would you choose for a ten-item shelf? How many graph bytes would it cost?
    Ok(())
}
