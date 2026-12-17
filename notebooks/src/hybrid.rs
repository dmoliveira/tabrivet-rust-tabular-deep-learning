pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🫖 12 · Can two searches beat one?
    //
    // **Online Retail · 128 products · `cargo notebooks hybrid`** · [Data](../examples/README.md#recommend-products-from-earlier-purchases) · [RankNet YAML](../examples/retail/ranking.yaml)
    //
    // ![A mug and teapot in the first list, scales and the same teapot in the second. Both point to the teapot.](../docs/assets/hybrid.webp)
    //
    // Try **text**, **shared buyers** and a **hybrid**. Look for two different wins: finding purchases in a pool of 50 and putting them near the top of a ten-item display.

    // ## 🗳️ 1 · Why did the teapot win?
    // In this toy example the mug leads on text, the scales lead on behavior and the teapot comes second twice. Instead of adding scores on different scales, add **votes**: `weight / (constant + rank)`. Rank starts at 1. An absent item gets no vote.

    use tabrivet::matrix::CsrMatrix;
    let constant = 60;
    let weights = [1., 1.];
    let text_scores = CsrMatrix::from_sorted_rows(3, [[(0, 0.9), (1, 0.7)]])?;
    let buyer_scores = CsrMatrix::from_sorted_rows(3, [[(1, 7.), (2, 12.)]])?;
    let votes = CsrMatrix::fuse_ranks(
        &[(&text_scores, weights[0]), (&buyer_scores, weights[1])],
        3,
        constant,
        256,
    )?;
    let names = ["Mug", "Teapot", "Scales"];
    let mut values = Vec::new();
    for item in votes.ranked_columns().next().unwrap() {
        let i = item as usize;
        values.push((names[i], f64::from(votes.get(0, i)?)));
    }
    lab::bars(&run.join("votes.svg"), "Combined votes ↑", &values, 5)?;

    // With equal weights, **2 / 62 beats 1 / 61**. Try `constant = 0`: now the three tie and smaller IDs come first. This rule is called [reciprocal rank fusion](../docs/features.md#6-combine-two-rankings).

    // ## 📖 2 · Freeze a catalog
    // Use descriptions known before April 2011. **TF-IDF** gives more weight to less common words. A history counts purchase days, so five copies on one day count once. Each method gets the same shopper and product IDs.

    use tabrivet::baskets::{PurchaseLog, Split};
    use tabrivet::{Config, features::Tfidf, fit, ranking::report_recommendations};
    let data = std::path::PathBuf::from("../examples/retail");
    let mut products = Vec::new();
    for entry in csv::Reader::from_path(data.join("catalog.csv"))?.deserialize() {
        let (id, name): (usize, String) = entry?;
        assert_eq!(id, products.len());
        products.push(name);
    }
    let events = csv::Reader::from_path(data.join("events.csv"))?
        .deserialize::<(u32, u64, usize)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let text = Tfidf::fit(&products, 1024)?.transform(&products)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let index = text.transpose()?;
    let budget: usize = 4 << 20;
    let links: usize = 10;
    let pool_size: usize = 50;
    assert!((11..=products.len()).contains(&pool_size));
    println!(
        "{} products · {links} links · {pool_size} candidates · weights {weights:?} · constant {constant}",
        products.len()
    );

    // ## 🗓️ 3 · Move the prediction date
    // Day 121 is 1 April. Each time, freeze history **before** the cutoff and count purchases in the next 61 days. The October–November test window stays out.
    //
    // - **Text:** find products closest to a shopper’s word profile.
    // - **Buyers:** link each item to ten others with similar buyers. Weight those links by the shopper’s purchase days.
    // - **Hybrid:** combine the two lists. Keep the same upper limit. Empty slots are allowed.

    let periods = ["Apr–May", "Jun–Jul", "Aug–Sep"];
    let mut recall = [[0.; 3]; 3];
    let mut reports = Vec::new();
    let mut validation = Vec::new();
    for (t, day) in [121, 182, 243].into_iter().enumerate() {
        let (past, labels) = log.window(day..day + 61)?;
        let history = past.history();
        let mut profiles = history.mul_sparse(&text, budget)?;
        profiles.normalize_rows();
        let by_text = profiles.mul_sparse_top_k(&index, pool_size, budget)?;
        let graph = history.presence_neighbors(links, 1, budget)?;
        let by_buyers = history.mul_sparse_top_k(&graph, pool_size, budget)?;
        let inputs = [(&by_text, weights[0]), (&by_buyers, weights[1])];
        let hybrid = lab::timed(&format!("{} · fuse", periods[t]), || {
            CsrMatrix::fuse_ranks(&inputs, pool_size, constant, budget)
        })?;
        let pools = [("Text", by_text), ("Buyers", by_buyers), ("Hybrid", hybrid)];
        for (method, (name, pool)) in pools.into_iter().enumerate() {
            let stats = report_recommendations(&labels, pool.ranked_columns(), &[10, pool_size])?;
            recall[method][t] = stats.ranking.at_k[1].recall;
            reports.push((day, name.to_string(), stats));
            if day == 243 {
                validation.push((name, pool));
            }
        }
    }

    // ## 📈 4 · How much of each basket did we find?
    // **Recall ↑** is the fraction of each buyer’s purchased products we found, averaged across buyers. Count **all** their purchases in the catalog, including those missing from every list. Each column is a new group of returning shoppers.

    lab::windows(
        &run.join("windows.svg"),
        &format!("Pool recall@{pool_size} ↑ · share found per buyer"),
        periods,
        &[
            ("Text", recall[0]),
            ("Buyers", recall[1]),
            ("Hybrid", recall[2]),
        ],
    )?;

    // ## 📏 5 · Was it just a longer list?
    // “Up to 50” does not mean 50 for everyone. On validation, give the hybrid exactly as many slots as text found **for that shopper**. If text returned eight items, keep the first eight hybrid items. The labels stay fixed.

    let (_, labels) = log.window(243..304)?;
    let control = {
        let text_pool = &validation[0].1;
        let hybrid_pool = &validation[2].1;
        let paired = hybrid_pool.ranked_columns().zip(text_pool.row_lengths());
        let matched = paired.map(|(mut ids, length)| {
            assert!(ids.len() >= length);
            ids.truncate(length);
            ids
        });
        report_recommendations(&labels, matched, &[10, pool_size])?
    };
    let text_rows = validation[0].1.summary().nonzero;
    assert_eq!(control.exposure[1].returned as usize, text_rows);
    println!("Text and matched hybrid: {text_rows} rows");
    println!(
        "Untrimmed hybrid: {} rows",
        validation[2].1.summary().nonzero
    );
    lab::bars(
        &run.join("matched.svg"),
        "Validation · pool recall (%) ↑",
        &[
            ("Text", 100. * recall[0][2]),
            ("Same lengths", 100. * control.ranking.at_k[1].recall),
            ("Hybrid", 100. * recall[2][2]),
        ],
        2,
    )?;
    reports.push((243, "Same lengths".to_string(), control));

    // With the defaults, **74.13% → 75.79%** at equal lengths. Filling more slots raised recall to **76.77%**. We still need to decide what to show first.

    // ## 🧠 6 · Train one neural ranker
    // Fit on April–July. August–September chooses the epoch. Every pool gets the **same** model, trained on full catalogs so the scores are comparable. Input features include purchase days, text similarity and buyer overlap.

    log.write_csv(&run.join("train.csv"), &[121..182, 182..243], Split::Train)?;
    let window = 243..304;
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

    // ## 🔟 7 · Choose ten products
    // **NDCG@10 ↑** rewards putting purchases earlier. **Catalog coverage** counts products appearing at least once across **all** lists, including shoppers who never returned. Compare it with relevance: showing every product somewhere need not help the next buyer.

    let mut quality = Vec::new();
    {
        let past = log.before(window.start)?;
        past.co_purchase_cosines()?;
        for (name, pool) in &validation {
            let lists = lab::timed(&format!("Rerank · {name}"), || {
                past.rerank(&model, Some(pool), 128, 10)
            })?;
            let result = report_recommendations(&labels, lists, &[10])?;
            let score = result.ranking.at_k[0];
            let exposure = result.exposure[0];
            println!(
                "{name}: {} buyers hit · {}/{} products shown · {} short lists",
                score.groups_with_hit,
                exposure.distinct_items,
                result.catalog_size,
                exposure.lists_shorter_than_k
            );
            let before = reports.iter().find(|r| r.0 == 243 && r.1 == *name).unwrap();
            quality.push((name.to_string(), before.2.ranking.at_k[0].ndcg));
            quality.push((format!("{name} + NN"), score.ndcg));
            reports.push((243, format!("{name} + NN"), result));
        }
    }
    lab::bars(
        &run.join("display.svg"),
        "Validation · NDCG@10 ↑ · NN = RankNet",
        &quality,
        4,
    )?;

    // Text alone ordered the first ten better than the hybrid. After RankNet, the hybrid reached **1,033 buyers vs 1,027** for text. The small difference came with more work: two searches and **9,686 extra rows** to score.

    // ## 🗂️ 8 · Reuse the index
    // If the catalog and buyer graph stay fixed, build them once. `HybridIndex` combines the two searches one shopper at a time. Try one and four threads on **the same August histories**. Each must reproduce the hybrid pool from step 3, down to the scores.
    //
    // `into_history` moves out the shopper IDs and counts together. This saves copying 2,920 IDs and 30,946 shopper–product entries, plus the offsets that mark each row.

    use tabrivet::matrix::HybridIndex;
    let (shopper_ids, queries) = log.before(243)?.into_history();
    assert_eq!(
        (shopper_ids.len(), queries.summary().nonzero),
        (2920, 30946)
    );
    let graph = queries.presence_neighbors(links, 1, budget)?;
    let serial =
        HybridIndex::new(text.clone(), graph.clone(), budget)?.with_fusion(weights, constant)?;
    println!("{} sparse bytes per index", serial.sparse_bytes());

    // Warm up each index once, then alternate which runs first. The chart shows the **median of five** full searches. Lower is faster. The timer stops before comparing scores. These local timings exclude setup and RankNet.
    //
    // In Evcxr, create and use the four-thread pool **in the same cell**. Each cell can load its own copy of the threading runtime.

    let mut times = [[0.; 5]; 2];
    {
        let parallel = HybridIndex::new(text.clone(), graph.clone(), budget)?
            .with_fusion(weights, constant)?
            .with_threads(4)?;
        let engines = [&serial, &parallel];
        for round in 0..=5 {
            for i in [round % 2, 1 - round % 2] {
                let start = std::time::Instant::now();
                let pool = engines[i].search(&queries, pool_size, budget)?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert!(pool == validation[2].1);
                if round > 0 {
                    times[i][round - 1] = ms;
                }
            }
        }
    }
    for row in &mut times {
        row.sort_unstable_by(f64::total_cmp);
    }
    lab::bars(
        &run.join("reuse.svg"),
        "Repeat search · median ms ↓",
        &[("1 thread", times[0][2]), ("4 threads", times[1][2])],
        2,
    )?;

    // ## 📬 9 · Read the best matches as they arrive
    // `search_each` emits lists in shopper order without storing another full pool. Take the first three **after** fusion. Searching with `k = 3` would also shrink both source lists and could change the winners.

    {
        let reference = &validation[2].1;
        let mut expected = reference.ranked_columns().enumerate();
        serial.search_each(&queries, pool_size, |row, ranked| {
            let (next, ids) = expected.next().unwrap();
            assert_eq!(row, next);
            assert!(ranked.iter().map(|p| p.0).eq(ids));
            for &(id, score) in ranked {
                assert_eq!(score, reference.get(row, id as usize)?);
            }
            if row == 0 {
                for &(id, score) in ranked.iter().take(3) {
                    println!("{score:.5} · {}", products[id as usize]);
                }
            }
            Ok(())
        })?;
        assert!(expected.next().is_none());
        println!("{} streamed scores matched", reference.summary().nonzero);
    }

    // ## ⏱️ 10 · Answer one shopper at a time
    // What if the shopper **never helped build the graph**? Split by shopper ID, not row position. Even IDs supply the graph. Odd IDs arrive one at a time with their own earlier purchases. Keep the August labels in arrival order.
    //
    // Create a session once. It reuses memory, not preferences. Read each answer before the next search. Here we copy just the ranked IDs to evaluate them together.

    {
        let (base, incoming): (Vec<_>, Vec<_>) =
            (0..shopper_ids.len()).partition(|&i| shopper_ids[i] % 2 == 0);
        let reference = queries.select_rows(&base, budget)?;
        let truth = labels.select_rows(&incoming, budget)?;
        let graph = reference.presence_neighbors(links, 1, budget)?;
        let service =
            HybridIndex::new(text.clone(), graph, budget)?.with_fusion(weights, constant)?;
        let mut session = service.session();
        let mut lists = Vec::with_capacity(incoming.len());
        for &row in &incoming {
            let hits = session.search(queries.row(row)?, pool_size)?;
            lists.push(hits.iter().map(|&(id, _)| id).collect::<Vec<_>>());
        }
        let scores = report_recommendations(&truth, lists, &[10, pool_size])?;
        println!("{} reference · {} incoming", base.len(), incoming.len());
        println!(
            "{} scores · recall@{pool_size} ↑ {:.2}% · NDCG@10 ↑ {:.4}",
            scores.exposure[1].returned,
            100. * scores.ranking.at_k[1].recall,
            scores.ranking.at_k[0].ndcg
        );
    }

    // With the defaults, **1,460 incoming shoppers** got 65,345 scores. Recall@50 was **77.95%**. The shoppers and graph changed, so this cannot tell us whether a smaller graph improved recall. [Set a deadline](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/requests.html#try-a-deadline) or run `cargo xtask requests --archive 128 --deadline-us 20` for timings on this split.

    // ## 💾 11 · Keep the evidence
    // `comparison.csv` distinguishes rows across **all shoppers** from hits among **buyers**. Run `cargo xtask hybrid` to compare the sources or `cargo xtask index` for fresh-process build time, repeat searches and peak RAM. This notebook keeps two indexes and reference pools in one process.

    let mut file = csv::Writer::from_path(run.join("comparison.csv"))?;
    file.write_record([
        "day",
        "method",
        "k",
        "rows",
        "short_lists",
        "products",
        "catalog_coverage",
        "buyers_hit",
        "hits",
        "hit_rate",
        "recall",
        "ndcg",
        "mrr",
    ])?;
    for (day, name, stats) in &reports {
        for (s, e) in stats.ranking.at_k.iter().zip(&stats.exposure) {
            file.serialize((
                day,
                name,
                s.k,
                e.returned,
                e.lists_shorter_than_k,
                e.distinct_items,
                e.catalog_coverage,
                s.groups_with_hit,
                s.hits,
                s.hit_rate,
                s.recall,
                s.ndcg,
                s.mrr,
            ))?;
        }
    }
    file.flush()?;
    println!("Model content · {}", model.content_sha256());

    // **Try next:** set `weights = [2., 1.]` to favor text. Rerun in a fresh folder. Do the first ten improve without losing pool recall? Keep both weights positive for the equal-length check.
    Ok(())
}
