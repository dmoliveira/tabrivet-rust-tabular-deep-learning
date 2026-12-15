pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🛍️ 27 · Can similar shoppers help us fill ten slots?
    //
    // **UCI Online Retail · `cargo notebooks shoppers`** · [Data and license](../examples/README.md#recommend-products-from-earlier-purchases) · [Base recipe](../examples/retail/ranking.yaml) · [With shopper votes](../examples/retail/shoppers.yaml)
    //
    // A shopper has bought just two of our 128 products. What else might they buy? Look at the baskets of people who bought the same things. Then check whether giving RankNet that extra clue helps a purchase make the top ten.

    // ## 🗓️ 1 · What did we know on 1 August?
    // Use descriptions available before April 2011. Read the day-ordered events through September. At each cutoff, freeze **everyone’s** history before the first label day. Even a neighbor’s later purchase would leak the answer.
    //
    // | Use | History | Purchase labels (end excluded) |
    // | --- | --- | --- |
    // | Train | Through March | April–May · `121..182` |
    // | Train | Through May | June–July · `182..243` |
    // | Validate | Through July | August–September · `243..304` |

    use tabrivet::baskets::{PurchaseLog, Split};
    use tabrivet::{Config, features::Tfidf, fit};
    let source = std::path::PathBuf::from("../examples/retail");
    let training = [121_u32..182, 182..243];
    let validation = 243_u32..304;
    let mut names = Vec::new();
    for record in csv::Reader::from_path(source.join("catalog.csv"))?.deserialize() {
        let (item, name): (usize, String) = record?;
        assert_eq!(item, names.len());
        names.push(name);
    }
    let log = {
        let text = Tfidf::fit(&names, 1024)?.transform(&names)?;
        let mut events = Vec::new();
        for record in csv::Reader::from_path(source.join("events.csv"))?.deserialize() {
            let event: (u32, u64, usize) = record?;
            if event.0 >= validation.end {
                break;
            }
            events.push(event);
        }
        PurchaseLog::from_sparse(text, events)?
    };
    let history = log.before(validation.start)?.history().summary();
    println!(
        "{} prior shoppers · {} products",
        history.rows, history.columns
    );

    // ## 👥 2 · Who gets a vote?
    // The base model counts **purchase days**: buying a bag on three days gives it three times the weight in the shopper’s text profile. For matching shoppers, the bag counts **once**. Binary cosine = shared products ÷ √(your distinct products × theirs).
    //
    // Skip yourself and anyone with no overlap. Keep up to `k` closest shoppers, breaking ties by smaller ID. A product’s vote is the share of their **cosine weight** belonging to its past buyers. With no matches the vote is zero. One person can support many products.
    //
    // **Try it:** change `shopper`, `product` (0–127) or `k` (1–4096) and rerun just this cell. Compare your choice (★) with 10, 50 and 200 neighbors. For shopper **1512**, product **53**, try **k = 8**. Why does the fraction fall at 10 even though the buyer count stays the same?

    let (title, weights) = {
        let shopper = 1754_u64;
        let product = 115_usize;
        let k = 200_usize;
        let past = log.before(validation.start)?;
        let row = past
            .shoppers()
            .binary_search(&shopper)
            .expect("Choose a prior shopper");
        let days = past.history().get(row, product)?;
        println!(
            "Shopper {shopper} · {} prior products · {product}: {} · {days} prior days",
            past.history().row(row)?.len(),
            names[product]
        );
        let mut sizes = vec![10, 50, 200, k];
        sizes.sort_unstable();
        sizes.dedup();
        let mut bars = Vec::new();
        for size in sizes {
            let result = past.shopper_votes(row, size)?;
            let mut buyers = 0;
            let mut support = 0.;
            let mut total = 0.;
            for peer in &result.neighbors {
                total += peer.weight;
                if past.history().get(peer.row, product)? > 0. {
                    buyers += 1;
                    support += peer.weight;
                }
            }
            let count = result.neighbors.len();
            let vote = f64::from(result.votes[product]);
            println!("k={size} · {buyers}/{count} buyers · weights {support:.3} of {total:.3}");
            let mark = if size == k { " ★" } else { "" };
            bars.push((format!("k={size}{mark}"), 100. * vote));
        }
        let title = format!("Shopper {shopper} · product {product} · buyer weight (%)");
        (title, bars)
    };
    lab::bars(&run.join("votes.svg"), &title, &weights, 2)?;

    // **1754 / 115:** none of the closest ten bought the tea glass. At 50, five did. At 200, **28 of 200** is 14% by head count, but their weight is **8.281 ÷ 67.512 = 12.27%**. That describes past baskets, not a 12.27% chance of buying the glass.

    // ## 🧾 3 · Give both models the same rows
    // Each query ranks all 128 products for one shopper at one cutoff, including repeats. `bought` is 1 for a purchase during the window. Training needs both labels in a query. Validation keeps every prior shopper. Even people without a training query can vote.
    //
    // Keep two numbers separate: **10 products** on the shelf, **200 shoppers** for the feature. The experiment above changes neither. To refit, rerun the output-folder cell, then this cell and the next.

    let slots = 10_usize;
    let peers = 200_usize;
    {
        let windows = std::slice::from_ref(&validation);
        for (file, ranges, split) in [
            ("train.csv", training.as_slice(), Split::Train),
            ("validation.csv", windows, Split::Evaluate),
        ] {
            let table = lab::timed(file, || {
                log.write_csv_with_votes(&run.join(file), ranges, split, &[slots], &[peers])
            })?;
            println!("{} labeled rows", table.content.metrics.rows());
        }
    }

    // ## 🧠 4 · Does the extra column help?
    // Fit each seed-42 recipe separately. The base recipe ignores `vote200`. Each model selects its best epoch on validation. Save **all 128 ranks** from its validation predictions so we can inspect products below tenth place. Tied scores keep input order.
    //
    // **NDCG@10 ↑** rewards every purchase in the ten, more near the top, relative to a perfect order. **MRR@10 ↑** averages 1 ÷ rank of the first purchase, or zero for a miss. Both average over the **1,161** shoppers with a catalog purchase, skipping **1,759** without one.

    let ranks = [run.join("base.csv"), run.join("vote200.csv")];
    for ((name, yaml), output) in [("Base", "ranking.yaml"), ("Vote200", "shoppers.yaml")]
        .into_iter()
        .zip(&ranks)
    {
        let recipe = run.join(yaml);
        std::fs::copy(source.join(yaml), &recipe)?;
        let config = Config::load(&recipe)?;
        lab::settings!(config);
        println!("{name} inputs: {:?}", config.schema.features);
        let model = lab::timed("Fit + load best epoch", || fit(&config, run.join(name)))?;
        let valid = &config.data.validation;
        let report = lab::timed("Evaluate validation", || {
            model.ranking_report(valid, 128, &[slots])
        })?;
        let top = report.at_k[0];
        println!(
            "{name} · NDCG@10 {:.6} · MRR@10 {:.6} · {} hits across {} shoppers",
            top.ndcg, top.mrr, top.hits, top.groups_with_hit
        );
        let rows = lab::timed("Save validation ranks", || {
            model.recommend_csv(valid, output, 128, "query", "item", names.len())
        })?;
        assert_eq!(rows, report.metrics.rows());
        println!("📦 {}", tabrivet::ProcessMemory::capture());
    }

    // **More hits, fewer shoppers reached.** NDCG rose from **0.5131 to 0.5173** and MRR from **0.6443 to 0.6502**. The lists contained 3,765 purchased products instead of 3,746, yet only 1,030 shoppers got a hit, down from 1,034. Peak RAM covers the whole process so far.

    // ## 🔎 5 · Which side of tenth place?
    // Among shoppers who bought exactly one catalog product in validation, take the lowest ID to gain a top-ten hit and the lowest to lose one. These illustrate the boundary, not a typical result.
    //
    // **Try it:** edit the pairs below without fitting again. Read `group,rank,item,score` one row at a time. The group key combines the cutoff day and shopper ID, both padded with zeros.

    {
        let pairs = [(1754_u64, 115_usize), (1512, 53)];
        let (past, bought) = log.window(validation.clone())?;
        for (shopper, product) in pairs {
            let row = past
                .shoppers()
                .binary_search(&shopper)
                .expect("Choose a prior shopper");
            let purchased = bought.get(row, product)? > 0.;
            let vote = past.shopper_votes(row, peers)?.votes[product];
            let query = format!("{:010}-{shopper:020}", validation.start);
            let item = product.to_string();
            let rank = |path: &std::path::Path| -> anyhow::Result<usize> {
                let mut file = csv::Reader::from_path(path)?;
                let mut record = csv::StringRecord::new();
                while file.read_record(&mut record)? {
                    if record[0] == query && record[2] == item {
                        return Ok(record[1].parse()?);
                    }
                }
                anyhow::bail!("Missing rank for {shopper} / {product}")
            };
            println!(
                "{shopper} / {product} · {} · bought: {purchased} · vote {vote:.4} · rank {} → {}",
                names[product],
                rank(&ranks[0])?,
                rank(&ranks[1])?
            );
        }
    }

    // **1754 / 115** moves **17 → 9**. The tea glass earns `1/log₂(10) ≈ 0.301` NDCG and `1/9` reciprocal rank. **1512 / 53** has stronger support (35 of 200 neighbors, 17.02% by weight), yet the pink lunch bag moves **10 → 12**. Its reciprocal rank drops from `1/10` to zero.
    //
    // **Try 1512 / 59 and 1512 / 60.** Which products took those slots? Compare ranks within a shopper: a refit can change every score. One seed and one period used for selection can’t tell us whether the small average gains will repeat.
    Ok(())
}
