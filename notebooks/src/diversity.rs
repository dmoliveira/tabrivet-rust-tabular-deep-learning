pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # ⏰ 18 · How many clocks belong on one shelf?
    //
    // **Online Retail · 128 products · `cargo notebooks diversity`** · [Data](../examples/README.md#recommend-products-from-earlier-purchases) · [RankNet YAML](../examples/retail/ranking.yaml)
    //
    // ![Three clocks on one shelf. A clock, cup and bag on another.](../docs/assets/diversity.webp)
    //
    // RankNet shows every product somewhere. But one shopper sees **three alarm clocks** in ten slots. Can we add variety without losing too many matches?

    // ## 🧩 1 · Two clocks or a clock and a cup?
    // Keep the first pick. For each open slot, choose the lowest **original rank + penalty × largest positive cosine to any previous pick**. Ties go to the earlier item. Here the clocks point in the same direction (cosine 1), the cup in a different one (cosine 0).

    use tabrivet::{matrix::DenseMatrix, ranking::Diversifier};
    {
        let items = DenseMatrix::from_flat(2, vec![1., 0., 2., 0., 0., 1.])?;
        let d = Diversifier::dense(&items)?;
        let names = ["Green clock", "Red clock", "Cup"];
        for p in [0, 1, 2] {
            let shelf = d.rerank(&[0, 1, 2], 2, p)?;
            println!("Penalty {p}: Green clock + {}", names[shelf[1] as usize]);
        }
    }

    // At 1 the red clock ties the cup at 3 and stays second. At 2 it costs 4 and the cup wins. The penalty uses **rank positions**, so we never have to rescale the network’s scores.

    // ## 🗓️ 2 · Freeze the catalog and fit once
    // Use descriptions known before April 2011. Train on April–May and June–July, each with its own earlier purchase history. August–September selects the epoch and lets us compare display rules. October–November stays closed.

    use tabrivet::baskets::{PurchaseLog, Split};
    use tabrivet::{Config, features::Tfidf, fit, ranking::report_discovery};
    let data = std::path::PathBuf::from("../examples/retail");
    let mut names = Vec::new();
    for record in csv::Reader::from_path(data.join("catalog.csv"))?.deserialize() {
        let (id, name): (usize, String) = record?;
        assert_eq!(id, names.len());
        names.push(name);
    }
    let events = csv::Reader::from_path(data.join("events.csv"))?
        .deserialize::<(u32, u64, usize)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text, events)?;
    let window = 243_u32..304;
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

    // ## 📋 3 · Keep just enough candidates
    // Score all 128 items for each shopper. Keep only **41 IDs** per shopper. An unused item in the top ten costs at most **10 + 32 = 42**. Even a completely different item at rank 42 can only tie it.

    let penalties = [0usize, 2, 4, 8, 16, 32];
    let keep = Diversifier::prefix_len(10, *penalties.iter().max().unwrap())?;
    let ranked = {
        let past = log.before(window.start)?;
        lab::timed("Rank all products", || past.rerank(&model, None, 128, keep))?
    };
    println!("{} shoppers × {keep} saved ranks", ranked.len());

    // ## 🔀 4 · Follow the red clock
    // Start with `penalty = 8`. Try `0`, `4` or `32` and rerun just this cell. Which products enter the first ten? Change `shopper` to try another row.

    let penalty = 8usize;
    let shopper = 0usize;
    {
        assert!(Diversifier::prefix_len(10, penalty)? <= keep);
        let past = log.before(window.start)?;
        let content = past.content_diversifier()?;
        let order = &ranked[shopper];
        let shelf = content.rerank(order, 10, penalty)?;
        println!("Slot  Original  Product · text penalty {penalty}");
        for (i, id) in shelf.iter().enumerate() {
            let old = order.iter().position(|x| x == id).unwrap() + 1;
            println!("{:>4}  {old:>8}  {}", i + 1, names[*id as usize]);
        }
    }

    // ## 🔎 5 · Try two ways to spot similar products
    // - **Text:** compare TF-IDF vectors of product descriptions.
    // - **Buyers:** transpose the history. Each product now has one count per shopper: days they bought it **before August**.
    //
    // Cache one cosine per product pair and use four threads across shoppers. Measure **both** kinds of overlap on each finished list. `diversity.csv` saves all 12 results and the first shopper’s ten IDs.

    let mut results = Vec::new();
    {
        let (past, labels) = log.window(window.clone())?;
        let counts = past.history().transpose()?;
        let text = past
            .content_diversifier()?
            .with_pair_cache(1 << 20)?
            .with_threads(4)?;
        let buyers = Diversifier::sparse(&counts)?
            .with_pair_cache(1 << 20)?
            .with_threads(4)?;
        println!("{} bytes per index, excluding inputs", text.storage_bytes());
        let mut csv = csv::Writer::from_path(run.join("diversity.csv"))?;
        csv.write_record([
            "signal",
            "penalty",
            "ndcg",
            "recall",
            "distinct",
            "repeat_hits",
            "first_time_hits",
            "buyers_with_new_hit",
            "text_overlap",
            "buyer_overlap",
            "first_shelf",
        ])?;
        for (signal, index) in [("Text", &text), ("Buyers", &buyers)] {
            for p in penalties {
                let name = format!("{signal} · {p}");
                let lists = lab::timed(&name, || index.rerank_lists(&ranked, 10, p))?;
                let report = report_discovery(past.history(), &labels, &lists, &[10])?;
                let rank = report.recommendations.ranking.at_k[0];
                let hits = report.at_k[0];
                let overlaps = [
                    text.report_overlap(&lists, 10)?,
                    buyers.report_overlap(&lists, 10)?,
                ];
                let [a, b] = overlaps.map(|m| {
                    assert_eq!((m.pairs, m.missing_pairs), (131_400, 0));
                    m.mean_positive_cosine.unwrap()
                });
                let ids = lists[0]
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(" ");
                csv.serialize((
                    signal,
                    p,
                    rank.ndcg,
                    rank.recall,
                    report.recommendations.exposure[0].distinct_items,
                    hits.repeat_hits,
                    hits.new_hits,
                    hits.groups_with_new_hit,
                    a,
                    b,
                    ids,
                ))?;
                results.push((name, a, b, rank.ndcg, hits.new_hits));
            }
        }
        csv.flush()?;
    }

    // ## 📏 6 · Measure variety with one ruler
    // Compare **text overlap ↓** across both rules. Average `max(0, cosine)` over 45 pairs per shelf × 2,920 shoppers. Smaller means less alike. Set `by_text = false` and rerun this cell to judge those same shelves by shared buyers instead.

    let by_text = true;
    let ruler = if by_text { "Text" } else { "Buyer" };
    let overlap: Vec<_> = results
        .iter()
        .map(|(name, a, b, _, _)| (name.clone(), if by_text { *a } else { *b }))
        .collect();
    lab::bars(
        &run.join(format!("overlap-{ruler}.svg")),
        &format!("{ruler} overlap ↓ · mean positive cosine"),
        &overlap,
        5,
    )?;

    // ## 🎯 7 · What happens to the best matches?
    // **NDCG@10 ↑** rewards purchases near the top. **Recall@10 ↑** in the CSV counts the fraction of each buyer’s purchases found. Average over the 1,161 shoppers who bought a catalog product in validation.

    let quality: Vec<_> = results
        .iter()
        .map(|(name, _, _, ndcg, _)| (name.clone(), *ndcg))
        .collect();
    lab::bars(&run.join("ndcg.svg"), "Validation · NDCG@10 ↑", &quality, 5)?;

    // ## 🛍️ 8 · Does variety mean discovery?
    // A **first-time hit** is a suggested product that the shopper bought in validation but never bought in the recorded history. All 128 products appeared somewhere under every rule. Did more people find something new?

    let discovery: Vec<_> = results
        .iter()
        .map(|(name, _, _, _, hits)| (name.clone(), *hits as f64))
        .collect();
    lab::bars(
        &run.join("discovery.svg"),
        "Validation · first-time hits@10 ↑",
        &discovery,
        0,
    )?;

    // **Text · 8** moved the red clock from second to fifth. Across all shelves, text overlap fell **0.11951 → 0.10117**. But NDCG slipped **0.51305 → 0.50712**, and first-time hits fell **206 → 198**. For discovery, try [reserving slots](repeats.ipynb) instead.
    //
    // **Your turn:** which two settings get text overlap ≤ 0.105 and NDCG@10 ≥ 0.50? Compare `buyers_with_new_hit` in `diversity.csv`. [Move the clock in the playbook](../docs/diversity.md#move-the-red-clock).
    Ok(())
}
