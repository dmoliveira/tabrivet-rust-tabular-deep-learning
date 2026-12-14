pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # ☕ 16 · Buy it again or try something new?
    //
    // **Online Retail · 128 products · `cargo notebooks repeats`** · [Data](../examples/README.md#recommend-products-from-earlier-purchases) · [RankNet YAML](../examples/retail/ranking.yaml)
    //
    // ![A familiar striped mug, an empty basket and a new teapot.](../docs/assets/repeats.webp)
    //
    // A shopper keeps buying the same mug. Should we save a spot for a teapot? Compare **ten suggestions** with and without reserved slots. Measure both the order of purchases and how often we predict a first purchase.

    // ## 🧩 1 · Fill four slots by hand
    // The usual list already includes tea. The new list starts with tea too. Reserve every second slot for the new list. What goes in the last slot?

    use tabrivet::ranking::{interleave_lists, report_discovery};
    {
        let products = ["Mug", "Tea", "Cup", "Teapot"];
        let usual = [[0, 1, 2]];
        let new = [[1, 3]];
        let shelf = interleave_lists(usual, new, 2, 4)?.next().unwrap();
        assert_eq!(shelf, [0, 1, 2, 3]);
        for (slot, id) in shelf.into_iter().enumerate() {
            println!("{} · {}", slot + 1, products[id as usize]);
        }
    }

    // Tea takes slot 2. Skip it in the usual list, move the cup to slot 3 and take the teapot at 4. If one list runs out, take the next unused product from the other.

    // ## 🗓️ 2 · Stop the clock on 1 August 2011
    // Use product descriptions known before April. Count a product once per purchase day. **New** means absent from this shopper’s recorded history. Check suggestions against distinct August–September purchases. Leave October–November for testing.

    use tabrivet::baskets::{PurchaseLog, Split};
    use tabrivet::{Config, features::Tfidf, fit};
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
    let budget: usize = 4 << 20;
    println!("{} products · 4 MiB per sparse output", names.len());

    // ## 🔎 3 · Retrieve three pools of up to 50
    // - **Votes:** each buyer splits one vote among the other products they bought. Keep up to 20 links per source product. Multiply by the shopper’s purchase-day counts.
    // - **Bonus:** add 1 per day the shopper bought the suggested product. This weight won on [two earlier windows](../docs/repeats.md#how-the-bonus-works).
    // - **Unseen:** exclude past purchases **before** picking the top 50 by votes. This can bring in new products that missed the bonus list.
    //
    // **Recall@50 ↑** is the average fraction of a returning buyer’s purchases found. Count *all* purchases in the denominator, even for the unseen pool.

    let pools = lab::timed("Retrieve three pools", || {
        let past = log.before(window.start)?;
        let h = past.history();
        let graph = h.peer_votes(20, budget)?;
        let votes = h.mul_sparse_top_k(&graph, 50, budget)?;
        let bonus = h.mul_sparse_add_top_k(&graph, h, 1., 50, budget)?;
        h.mul_sparse_top_k_excluding(&graph, h, 50, budget)
            .map(|unseen| [votes, bonus, unseen])
    })?;
    let mut recall = Vec::new();
    {
        let (past, labels) = log.window(window.clone())?;
        for (name, pool) in ["Votes", "Bonus", "Unseen"].into_iter().zip(&pools) {
            let stats = report_discovery(past.history(), &labels, pool.ranked_columns(), &[50])?;
            let counts = stats.at_k[0];
            println!(
                "{name}: {} repeat and {} first-time hits",
                counts.repeat_hits, counts.new_hits
            );
            recall.push((
                name.to_string(),
                100. * stats.recommendations.ranking.at_k[0].recall,
            ));
        }
    }
    lab::bars(
        &run.join("pools.svg"),
        "Pool recall@50 (%) ↑ · validation",
        &recall,
        2,
    )?;

    // The bonus finds **79.52%**, up from **70.11%** with votes. But it drops first-time hits from **1,829 to 1,634**. What will shoppers see in just ten slots?

    // ## 🧠 4 · Train one RankNet
    // Train on April–May and June–July, using earlier history at each cutoff. The network sees all 128 products in each training query. August–September chooses the epoch, so these comparisons are **validation** results.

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

    // ## 🔀 5 · Keep two orders for each pool
    // **Raw** uses retrieval scores. **RankNet** orders those same candidates by learned scores. If the same shopper and product appear in several pools, score that pair once. Each pool still gets its own top ten. We only need ten IDs per source to fill ten slots.

    let raw = pools.each_ref().map(|pool| {
        pool.ranked_columns()
            .map(|mut ids| {
                ids.truncate(10);
                ids
            })
            .collect::<Vec<_>>()
    });
    let ranked = {
        let past = log.before(window.start)?;
        lab::timed("Rerank three pools together", || {
            past.rerank_pools(&model, pools.each_ref(), 128, 10)
        })?
    };
    println!("{} shoppers · 3 pools · 2 orders", ranked[0].len());

    // ## 🎛️ 6 · Choose when to make room
    // Start with `every = 3`: prefer unseen products at positions **3, 6, 9**. Try `2` or `5` and rerun steps 6–8. Keep the network and both orders fixed.
    //
    // **NDCG@10 ↑** rewards correct suggestions near the top. A **hit** is a suggested product bought during validation. Every match counts at its original position.

    let every: usize = 3;
    assert!((1..=10).contains(&every));
    let mut results = Vec::new();
    {
        let (past, labels) = log.window(window.clone())?;
        let h = past.history();
        for (order, [plain, bonus, unseen]) in [("raw", &raw), ("RankNet", &ranked)] {
            let mixed = interleave_lists(bonus, unseen, every, 10)?;
            let reports = [
                report_discovery(h, &labels, plain, &[10])?,
                report_discovery(h, &labels, bonus, &[10])?,
                report_discovery(h, &labels, unseen, &[10])?,
                report_discovery(h, &labels, mixed, &[10])?,
            ];
            for (name, report) in ["Votes", "Bonus", "Unseen", "Mixed"]
                .into_iter()
                .zip(reports)
            {
                results.push((order.to_string(), name.to_string(), report));
            }
        }
    }
    let quality: Vec<_> = results
        .iter()
        .map(|(order, name, report)| {
            (
                format!("{name} {order}"),
                report.recommendations.ranking.at_k[0].ndcg,
            )
        })
        .collect();
    lab::bars(
        &run.join(format!("order-{every}.svg")),
        &format!("NDCG@10 ↑ · mixed reserves 1 in {every}"),
        &quality,
        4,
    )?;

    // ## 🫖 7 · Count first purchases
    // With the default interval, RankNet takes the **mixed** list from **0.4600 to 0.4733**. Does it also help discovery? Compare each raw bar with its RankNet partner.

    let discovery: Vec<_> = results
        .iter()
        .map(|(order, name, report)| (format!("{name} {order}"), report.at_k[0].new_hits as f64))
        .collect();
    lab::bars(
        &run.join(format!("new-{every}.svg")),
        &format!("First-time hits@10 ↑ · mixed reserves 1 in {every}"),
        &discovery,
        0,
    )?;

    // At **1 in 3**, RankNet lifts the mixed list from **366 to 463** first-time hits. For plain votes, it cuts them from **549 to 252**. The same network can push discovery in either direction.

    // ## 🧾 8 · Count buyers as well as hits
    // **Buyers** counts people with at least one first-time hit. Hit counts and quality use the 1,161 buyers with purchases. **Distinct** counts the products shown across all 2,920 shoppers, even those who bought nothing.

    {
        let mut out = csv::Writer::from_path(run.join(format!("shelf-{every}.csv")))?;
        out.write_record([
            "order",
            "policy",
            "step",
            "ndcg_at_10",
            "recall_at_10",
            "repeat_hits",
            "new_hits",
            "buyers_with_new_hit",
            "distinct_at_10",
            "returned",
        ])?;
        println!("Order    Shelf       Repeat hits   New hits    Buyers   Distinct");
        for (order, name, report) in &results {
            let step = if name == "Mixed" { every } else { 0 };
            let rank = report.recommendations.ranking.at_k[0];
            let shown = report.recommendations.exposure[0];
            let hits = report.at_k[0];
            let buyers = hits.groups_with_new_hit;
            println!(
                "{order:8} {name:8} {:14} {:10} {buyers:9} {:10}",
                hits.repeat_hits, hits.new_hits, shown.distinct_items
            );
            out.serialize((
                order,
                name,
                step,
                rank.ndcg,
                rank.recall,
                hits.repeat_hits,
                hits.new_hits,
                buyers,
                shown.distinct_items,
                shown.returned,
            ))?;
        }
        out.flush()?;
    }

    // **Your call:** can you reach 450 first-time hits and NDCG@10 ≥ 0.47? Compare `shelf-2.csv`, `shelf-3.csv` and `shelf-5.csv`. How many different buyers get a first-time hit?
    Ok(())
}
