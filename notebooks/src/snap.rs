pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🃏 42 · Can fewer matches reach more buyers?
    //
    // **UCI Online Retail · 128 products · `cargo notebooks snap`** · [Data and license](../examples/README.md#recommend-products-from-earlier-purchases) · [Interactive comparison](../docs/buyer-bm25.md#who-gets-a-match)
    //
    // ![A goldfinch looks at two cards showing the same butterfly as the one stitched onto a felt heart beside a bouquet.](../docs/assets/snap.webp)
    //
    // Shopper 2738 bought felt flowers and butterfly hearts. Can their purchase history lead us to **Snap cards**? [Compare the fifth suggestion](../docs/buyer-bm25.md#follow-shopper-2738), then count matches two ways: by product and by person.

    // ## 📅 1 · Stop the clock on 1 October 2011
    // Read 79,150 records. Count each product once per purchase day **before** day 304. Keep the same rows for October–November labels, even when a shopper buys nothing. The window budget covers both sparse matrices and the shopper IDs.

    use std::path::Path;
    use tabrivet::{
        baskets::PurchaseHistory, features::Bm25Params, ranking::report_discovery_by_query,
    };
    let window = lab::timed("Read events and split", || {
        let file = Path::new("../examples/retail/events.csv");
        PurchaseHistory::from_csv(file, 128, 79_150)?.window(304..365, 467_536)
    })?;
    let bytes = std::mem::size_of_val(window.shoppers.as_slice())
        + window.history.summary().sparse_bytes
        + window.labels.summary().sparse_bytes;
    println!("{} shoppers · {bytes} window bytes", window.shoppers.len());
    println!("{} later purchases", window.labels.summary().nonzero);

    // ## ⚖️ 2 · Build two graphs from exactly the same past
    // **Cosine** counts shared buyers relative to the size of each product’s buyer group. **BM25** gives more weight to buyers who bought few different products. Extra purchase days have diminishing influence. Use `k1 = 1.2` and `b = 0.75`.
    //
    // Keep ten links to other products. Multiply each link by the shopper’s days with its source product, sum by destination and keep up to 50 suggestions. A repeat can come back through a different product. Allow 4 MiB per sparse output.

    let budget = 4 << 20;
    let names = ["Cosine", "BM25"].map(String::from);
    let graphs = [
        lab::timed("Cosine links", || {
            window.history.presence_neighbors(10, 1, budget)
        })?,
        lab::timed("BM25 links", || {
            window
                .history
                .bm25_neighbors(10, Bm25Params::default(), budget)
        })?,
    ];
    let mut pools = Vec::new();
    for (name, graph) in names.iter().zip(&graphs) {
        let pool = lab::timed(&format!("{name} batch"), || {
            window.history.mul_sparse_top_k(graph, 50, budget)
        })?;
        println!(
            "{name}: {} graph bytes · {} suggestions · {} pool bytes",
            graph.summary().sparse_bytes,
            pool.summary().nonzero,
            pool.summary().sparse_bytes
        );
        pools.push(pool);
    }

    // Each graph uses **11,272 bytes** on a 64-bit host. The pools differ in size. These are logical bytes; peak RAM includes both graphs, both pools and the rest of the process. The timers show one run. [Compare repeated measurements](../docs/buyer-bm25.md#time-and-ram).

    // ## 🦋 3 · Look at shopper 2738
    // Earlier: butterfly hearts (44) on one day and flowers (46) on three. Later: Snap cards (25), a second card game (26) and butterfly hearts (44). A **first-time hit** is a later purchase missing from this shopper’s earlier records.
    //
    // Set `slots` anywhere from 1 to 50. Try **4**, then **5**, and rerun steps 3–6. Keep the graphs and pools fixed. Each run replaces the CSVs and charts in this folder. `ranks.csv` saves both complete lists so you can see what missed the cutoff.

    let slots = 10_usize;
    assert!((1..=50).contains(&slots));
    {
        let row = window.shoppers.binary_search(&2738).unwrap();
        let past = window.history.row(row)?;
        let later = window.labels.row(row)?;
        println!("Earlier (ID, days): {past:?}");
        println!("Later (ID, 1):     {later:?}");
        let mut csv = csv::Writer::from_path(run.join("ranks.csv"))?;
        csv.write_record(["method", "rank", "item", "seen", "bought"])?;
        for (name, pool) in names.iter().zip(&pools) {
            let ids = pool.ranked_columns().nth(row).unwrap();
            println!("{name}: {:?}", &ids[..slots.min(ids.len())]);
            for (i, &id) in ids.iter().enumerate() {
                let seen = past.iter().any(|p| p.0 == id);
                let bought = later.iter().any(|p| p.0 == id);
                csv.serialize((name, i + 1, id, seen, bought))?;
            }
        }
        csv.flush()?;
    }

    // Both lists put the hearts second. Only BM25 puts the Snap cards fifth. Neither finds product 26, so even the better list finds at most two of this buyer’s three purchases.

    // ## 🎯 4 · Check every list length in one pass
    // `report_discovery_by_query` reads each ranked list once. The callback keeps just the selected length for each returning buyer. Pair the methods by row, including buyers with zero hits.

    let depths: Vec<_> = (1..=50).collect();
    let mut paired = vec![[(0_u64, 0_u64); 2]; window.shoppers.len()];
    let mut reports = Vec::new();
    for (i, pool) in pools.iter().enumerate() {
        let report = report_discovery_by_query(
            &window.history,
            &window.labels,
            pool.ranked_columns(),
            &depths,
            |row, counts| {
                if counts.k == slots {
                    paired[row][i] = (counts.new_hits, counts.repeat_hits);
                }
            },
        )?;
        reports.push(report);
    }

    // **NDCG ↑** rewards earlier hits. **Recall ↑** divides hits by *all* later purchases for each buyer, then averages. **MAP ↑** rewards precision at each hit. All three use the 1,521 buyers with labels. Count product exposure across all 3,351 shoppers.

    let mut order = Vec::new();
    let mut hits = Vec::new();
    let mut reach = Vec::new();
    for (name, report) in names.iter().zip(&reports) {
        let counts = report.at_k[slots - 1];
        let rank = report.recommendations.ranking.at_k[slots - 1];
        let shown = report.recommendations.exposure[slots - 1];
        order.push((name.clone(), rank.ndcg));
        hits.push((name.clone(), counts.new_hits as f64));
        reach.push((name.clone(), counts.groups_with_new_hit as f64));
        println!(
            "{name} · recall {:.2}% · {} repeat hits · {} distinct products shown",
            100. * rank.recall,
            counts.repeat_hits,
            shown.distinct_items
        );
    }
    lab::bars(
        &run.join("order.svg"),
        &format!("NDCG@{slots} ↑"),
        &order,
        5,
    )?;

    // Save the full comparison. Open `depths.csv` and find `k = 50`. Does the method with higher recall return more suggestions in total?

    {
        let mut csv = csv::Writer::from_path(run.join("depths.csv"))?;
        csv.write_record([
            "method",
            "graph_bytes",
            "k",
            "ndcg",
            "recall",
            "map",
            "new_hits",
            "repeat_hits",
            "buyers_with_new_hit",
            "buyers_with_repeat_hit",
            "distinct_items",
            "returned",
        ])?;
        for (i, report) in reports.iter().enumerate() {
            let scores = &report.recommendations;
            let bytes = graphs[i].summary().sparse_bytes;
            for (j, counts) in report.at_k.iter().enumerate() {
                let rank = scores.ranking.at_k[j];
                let shown = scores.exposure[j];
                csv.serialize((
                    &names[i],
                    bytes,
                    counts.k,
                    rank.ndcg,
                    rank.recall,
                    rank.map,
                    counts.new_hits,
                    counts.repeat_hits,
                    counts.groups_with_new_hit,
                    counts.groups_with_repeat_hit,
                    shown.distinct_items,
                    shown.returned,
                ))?;
            }
        }
        csv.flush()?;
    }

    // ## 🃏 5 · Count purchases, then people
    // Three different first-time purchases on one list give **three hits** but reach **one buyer**. Predict which bar changes the most when we count each buyer once.

    lab::bars(
        &run.join("hits.svg"),
        &format!("First-time hits@{slots} ↑"),
        &hits,
        0,
    )?;

    lab::bars(
        &run.join("reach.svg"),
        &format!("Buyers with a first-time hit@{slots} ↑"),
        &reach,
        0,
    )?;

    // At ten, BM25 finds **612** first-time purchases to cosine’s **614**. But it reaches **434** buyers to cosine’s **422**. Does that mean just twelve people gain a match?

    // ## 🧾 6 · Find who gained and who lost
    // Open `buyers.csv` and find 2738. **Both** means each list found at least one first-time purchase for that buyer. The products need not be the same. **Neither** can include repeat hits.

    {
        let mut csv = csv::Writer::from_path(run.join("buyers.csv"))?;
        csv.write_record([
            "shopper",
            "k",
            "cosine_new",
            "cosine_repeat",
            "bm25_new",
            "bm25_repeat",
            "first_time",
        ])?;
        let groups = ["Cosine only", "Both", "BM25 only", "Neither"];
        let mut totals = [0; 4];
        for (row, &[(a, ar), (b, br)]) in paired.iter().enumerate() {
            if window.labels.row(row)?.is_empty() {
                continue;
            }
            let group = match (a > 0, b > 0) {
                (true, false) => 0,
                (true, true) => 1,
                (false, true) => 2,
                (false, false) => 3,
            };
            totals[group] += 1;
            csv.serialize((window.shoppers[row], slots, a, ar, b, br, groups[group]))?;
        }
        csv.flush()?;
        for (group, total) in groups.into_iter().zip(totals) {
            println!("{group}: {total}");
        }
    }

    // **At ten:** 368 buyers get a first-time hit from both, 54 only from cosine and 66 only from BM25. The net gain of 12 hides a change for **120 buyers**. Try 20 slots. Then [switch to 2,877 products](../docs/buyer-bm25.md#who-gets-a-match). Can the net change be zero even when 200 buyers switch groups?
    Ok(())
}
