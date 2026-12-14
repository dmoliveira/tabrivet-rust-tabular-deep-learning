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
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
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
    assert!((11..=products).contains(&pool_size));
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

    // ## ⚡ 5 · Rerank directly in memory
    // Build the shared co-purchase table once before timing. `Some(pool)` sends only those products to RankNet. `None` sends all 128. `rerank` returns one list per shopper, including empty lists. Score every list against the **full** label matrix.

    let batch_size = 128;
    let mut comparisons = vec![("Text only".to_string(), 0, at10)];
    let mut timings = Vec::new();
    {
        let snapshot = log.before(window.start)?;
        snapshot.co_purchase_cosines()?;
        for (name, pool) in [
            ("10".to_string(), Some(&small)),
            (pool_size.to_string(), Some(&large)),
            ("all".to_string(), None),
        ] {
            let start = std::time::Instant::now();
            let lists = snapshot.rerank(&model, pool, batch_size, 10)?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let result = report_shortlists(&labels, &lists, &[10])?.at_k[0];
            let rows = pool.map_or(shoppers * products, |p| p.summary().nonzero);
            println!(
                "Pool {name} → 10 · {rows} rows · {} buyers matched · {:.2}% recall",
                result.groups_with_hit,
                result.recall * 100.
            );
            timings.push((format!("Pool · {name}"), ms));
            comparisons.push((format!("RankNet · {name}"), rows, result));
        }
    }
    assert_eq!(comparisons[1].2.hits, at10.hits);
    assert_eq!(comparisons[3].2, reference.at_k[0]);

    // Each timer covers feature construction, scoring and returning IDs once. It excludes retrieval, fitting and evaluation. For fresh-process medians with peak RAM, run the benchmark in the last step.

    lab::bars(
        &run.join("elapsed.svg"),
        "Rerank in memory · one pass (ms) ↓",
        &timings,
        2,
    )?;

    // ## 📊 6 · Did reordering help?
    // **NDCG@10 ↑** gives more credit for matches near the top. A perfect order scores 1. Even if the first ten products stay the same, their order can improve. Compare each result with scoring the whole catalog.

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
    // In the reference run, the 50-item pool sent **68% fewer rows** to the network than all 128 products. Validation NDCG@10 fell from **0.5131 to 0.5119**. Seven fewer buyers got a match.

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

    // ## 📁 8 · Optional CSVs and a repeatable benchmark
    // Set `export_csv = true` to inspect each pool and the ten recommendations in `group,rank,item,score` order. For a matched speed and RAM comparison, run the printed Cargo command from the repository root.

    let export_csv = false;
    if export_csv {
        let snapshot = log.before(window.start)?;
        for (k, pool) in [(10, &small), (pool_size, &large)] {
            let input = run.join(format!("pool-{k}.csv"));
            let output = run.join(format!("ranked-{k}.csv"));
            snapshot.shortlist_csv(&input, pool)?;
            model.recommend_csv(&input, &output, batch_size, "query", "item", 10)?;
        }
    }
    {
        let checkpoint = run.join("ranker/best.safetensors").canonicalize()?;
        let root = std::path::Path::new("..").canonicalize()?;
        let path = checkpoint.strip_prefix(&root).unwrap_or(&checkpoint);
        println!("cargo xtask rerank \"{}\"", path.display());
    }

    // **Try next:** set `pool_size = 25` in step 2 and rerun with a fresh folder. How much recall do you keep? The [benchmark](../docs/candidates.md#time-the-ranking-step) always uses 10, 50 and the full catalog.
    Ok(())
}
