pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🕰️ 11 · How many products should reach the ranker?
    //
    // **Online Retail · validation only · `cargo notebooks candidates`**
    //
    // ![Catalog cards pass through a sparse matrix to find three alarm clocks](../docs/assets/candidates.webp)
    //
    // Find similar products cheaply, then ask one neural model to order them. Compare **10**, **50** and **all 128** candidates for the same ten display slots. [Data](../examples/README.md#recommend-products-from-earlier-purchases) · [RankNet recipe](../examples/retail/ranking.yaml)

    // ## 🗓️ 1 · Keep future purchases separate
    // Product descriptions were available before April. Count purchases through July. Day 243 is 1 August. Only August–September supply labels; October–November stay out of this experiment.

    use tabrivet::baskets::{PurchaseLog, Split};
    use tabrivet::{Config, features::Tfidf, fit, ranking::report_shortlists};
    let data = std::path::PathBuf::from("../examples/retail");
    let mut names = Vec::new();
    for row in csv::Reader::from_path(data.join("catalog.csv"))?.deserialize() {
        let (item, name): (usize, String) = row?;
        assert_eq!(item, names.len());
        names.push(name);
    }
    let events = csv::Reader::from_path(data.join("events.csv"))?
        .deserialize::<(u32, u64, usize)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let budget = 4 << 20;
    let text = Tfidf::fit(&names, 1024)?.transform(&names)?;
    let log = PurchaseLog::new(text.to_dense(budget)?, events)?;
    let window = 243..304;
    let (labels, mut profiles) = {
        let (snapshot, labels) = log.window(window.clone())?;
        let profiles = snapshot.history().mul_sparse(&text, budget)?;
        (labels, profiles)
    };
    let (shoppers, products) = labels.shape();
    let mut eligible = 0;
    for row in 0..shoppers {
        eligible += usize::from(!labels.row(row)?.is_empty());
    }
    println!(
        "{shoppers} histories · {eligible} buyers · {} distinct shopper–product matches",
        labels.summary().nonzero
    );

    // ## 🔍 2 · Retrieve by description
    // **History × text** gives one word profile per shopper. Normalize to unit length. Multiplying by **textᵀ** now gives cosine similarities. Keep only positive scores. Returning shoppers can buy the same product again.

    profiles.normalize_rows();
    let index = text.transpose()?;
    let pool_size = 50;
    let label = format!("Retrieve {pool_size}");
    let small = lab::timed("Retrieve 10", || {
        profiles.mul_sparse_top_k(&index, 10, budget)
    })?;
    let large = lab::timed(&label, || {
        profiles.mul_sparse_top_k(&index, pool_size, budget)
    })?;
    for id in small.ranked_columns().next().unwrap().iter().take(3) {
        println!(
            "{:.3} · {}",
            small.get(0, *id as usize)?,
            names[*id as usize]
        );
    }

    // ## 📏 3 · Find the ceiling
    // **Recall ↑** is the fraction of each buyer’s purchased products we found, averaged over all buyers. If a shortlist contains none of their purchases, their recall is zero. The ranker cannot recover anything outside this list.

    let at10 = report_shortlists(&labels, small.ranked_columns(), &[10])?.at_k[0];
    let wider = report_shortlists(&labels, large.ranked_columns(), &[pool_size])?.at_k[0];
    lab::bars(
        &run.join("retrieval.svg"),
        "Validation · candidate recall (%) ↑",
        &[
            ("Retrieve 10", 100. * at10.recall),
            (&label, 100. * wider.recall),
        ],
        2,
    )?;

    // How much work reaches the network? Some shoppers have fewer matching products than the requested limit. This chart counts **all** scored rows, including shoppers who do not buy again.

    lab::bars(
        &run.join("rows.svg"),
        "Rows sent to RankNet ↓",
        &[
            ("Retrieve 10", small.summary().nonzero as f64),
            (&label, large.summary().nonzero as f64),
            ("All products", (shoppers * products) as f64),
        ],
        0,
    )?;

    // ## 🧠 4 · Train once on the full catalog
    // Fit on two earlier windows. Validation chooses the epoch. Use the **same** network for every candidate budget. The full-catalog report gives the reference for ten slots.

    let valid = run.join("validation.csv");
    log.write_csv(&run.join("train.csv"), &[121..182, 182..243], Split::Train)?;
    log.write_csv(&valid, std::slice::from_ref(&window), Split::Evaluate)?;
    let recipe = run.join("ranking.yaml");
    std::fs::copy(data.join("ranking.yaml"), &recipe)?;
    let config = Config::load(&recipe)?;
    lab::settings!(config);
    let model = lab::timed("Fit + load best epoch", || fit(&config, run.join("ranker")))?;
    let reference = model.ranking_report(&valid, 128, &[10])?;
    assert_eq!(reference.positive_rows, labels.summary().nonzero as u64);

    // ## 🪜 5 · Rerank and count the misses
    // Rebuild the same snapshot without labels and export only selected rows. `recommend_csv` writes `group,rank,item,score`. Restore the original shopper order, keeping an empty list for anyone with no recommendations. Compare with the **full** label matrix.

    let mut comparisons = vec![("Text only".to_string(), 0, at10)];
    {
        let snapshot = log.before(window.start)?;
        for (k, pool) in [(10, &small), (pool_size, &large)] {
            let input = run.join(format!("pool-{k}.csv"));
            let output = run.join(format!("ranked-{k}.csv"));
            snapshot.shortlist_csv(&input, pool)?;
            lab::timed(&format!("Rank up to {k} · CSV in/out"), || {
                model.recommend_csv(&input, &output, 128, "query", "item", 10)
            })?;
            let mut lists = vec![Vec::new(); shoppers];
            for record in csv::Reader::from_path(&output)?.deserialize() {
                let (key, rank, id, _): (String, usize, u32, f64) = record?;
                let (day, shopper) = key.split_once('-').unwrap();
                assert_eq!(day.parse::<u32>()?, window.start);
                let row = snapshot
                    .shoppers()
                    .binary_search(&shopper.parse()?)
                    .unwrap();
                assert_eq!(rank, lists[row].len() + 1);
                lists[row].push(id);
            }
            let result = report_shortlists(&labels, &lists, &[10])?.at_k[0];
            println!(
                "Pool {k} → 10 · {} buyers matched · {:.2}% recall",
                result.groups_with_hit,
                result.recall * 100.
            );
            if k == 10 {
                assert_eq!(result.hits, at10.hits);
            }
            comparisons.push((format!("RankNet · {k}"), pool.summary().nonzero, result));
        }
    }

    // ## 📊 6 · Did reordering help?
    // **NDCG@10 ↑** gives more credit for matches near the top. A perfect order scores 1. Even if the first ten products stay the same, their order can improve. Compare each result with scoring the whole catalog.

    let full = reference.at_k[0];
    println!(
        "All → 10 · {} buyers matched · {:.2}% recall",
        full.groups_with_hit,
        full.recall * 100.
    );
    comparisons.push(("RankNet · all".to_string(), shoppers * products, full));
    let quality: Vec<_> = comparisons
        .iter()
        .map(|(name, _, s)| (name.clone(), s.ndcg))
        .collect();
    lab::bars(
        &run.join("rerank.svg"),
        "Validation · NDCG@10 ↑",
        &quality,
        4,
    )?;

    // ## 💾 7 · Save the comparison
    // In the reference run, the 50-item pool sent **68% fewer rows** to the network than all 128 products. Validation NDCG@10 fell from **0.5131 to 0.5119**. Seven fewer buyers got a match. Row counts alone cannot tell you total runtime.

    let mut csv = csv::Writer::from_path(run.join("comparison.csv"))?;
    csv.write_record([
        "method",
        "network_rows",
        "buyers",
        "hits",
        "buyers_hit",
        "recall",
        "ndcg",
        "mrr",
    ])?;
    for (method, rows, scores) in &comparisons {
        csv.serialize((
            method,
            rows,
            eligible,
            scores.hits,
            scores.groups_with_hit,
            scores.recall,
            scores.ndcg,
            scores.mrr,
        ))?;
    }
    csv.flush()?;
    println!("Model content · {}", model.content_sha256());

    // **Try next:** set `pool_size = 25` in step 2 and rerun with a fresh folder. What fraction of the full-catalog rows did you score? Check recall as well as ordering.
    Ok(())
}
