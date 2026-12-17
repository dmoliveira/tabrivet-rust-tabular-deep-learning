pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🛒 39 · Where did all five suggestions go?
    //
    // **UCI Online Retail · 128 products · `cargo notebooks trolley`** · [Data and license](../examples/README.md#recommend-products-from-earlier-purchases) · [Full catalog study](../docs/dense-filter.md)
    //
    // ![A wren pushes a trolley past a shelf of gifts toward a blue bag with a rocket on it.](../docs/assets/dense-filter.webp)
    //
    // Suggest five products the shop sold last week that the shopper has never bought. Should we find the top five first, then cross out the ones we can’t offer?

    // ## 📅 1 · Open the shop on 1 October 2011
    // Day 0 is 1 December 2010. Products **active** in the previous week sold on days 297 through 303. A recent sale is a clue, not a stock count. The descriptions were fixed before April.

    use std::{collections::BTreeSet, path::PathBuf};
    use tabrivet::ranking::{CosineIndex, SparseCosineIndex, report_recommendations};
    use tabrivet::{Embeddings, baskets::PurchaseLog, features::Tfidf, matrix::CsrMatrix};
    let data = PathBuf::from("../examples/retail");
    let mut names = Vec::new();
    for record in csv::Reader::from_path(data.join("catalog.csv"))?.deserialize() {
        let (id, title): (usize, String) = record?;
        assert_eq!(id, names.len());
        names.push(title);
    }
    let events = csv::Reader::from_path(data.join("events.csv"))?
        .deserialize::<(u32, u64, usize)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let active: Vec<_> = events
        .iter()
        .filter(|e| (297..304).contains(&e.0))
        .map(|e| e.2)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(
        (names.len(), events.len(), active.len()),
        (128, 79_150, 126)
    );

    // ## 🧺 2 · Keep all the clues
    // Give a product one vote for each day the shopper bought it. Multiply those counts by the TF-IDF word vectors. Even products we can’t recommend help describe this shopper. Normalize each sum to length one.

    let budget = 64 << 20;
    let encoder = Tfidf::fit(&names, 16_384)?;
    let text = encoder.transform(&names)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let (shoppers, history) = log.before(304)?.into_history();
    assert_eq!(shoppers[0], 0);
    let mut words = history.mul_sparse(&text, budget)?;
    words.normalize_rows();
    let profiles = words.to_dense(budget)?;
    assert_eq!(profiles.shape(), (3351, 233));
    println!("3,351 shoppers · 233 words · 64 MiB budget per matrix");

    // ## 🔎 3 · Cross out the old favorites
    // **After** removes ineligible products from the global top five. **Within** scores only eligible rows of the same index. The active IDs are sorted and unique, and filtering keeps that order.

    fn unseen(active: &[usize], history: &[(u32, f32)], ids: &mut Vec<usize>) {
        ids.clear();
        ids.extend(active.iter().copied().filter(|&id| {
            history
                .binary_search_by_key(&(id as u32), |entry| entry.0)
                .is_err()
        }));
    }
    let products = text.to_dense(budget)?;
    let packed = CosineIndex::quantized(products.rows())?;
    let exact = CosineIndex::from_embeddings(products)?;
    let mut eligible = Vec::with_capacity(active.len());
    unseen(&active, history.row(0)?, &mut eligible);
    assert_eq!(eligible.len(), 102);
    let mut after = exact.search(profiles.row(0)?, 5)?;
    for &(id, score) in &after {
        println!("Global · {score:.5} · {id} · {}", names[id]);
    }
    after.retain(|(id, _)| eligible.binary_search(id).is_ok());
    let within = exact.search_within(profiles.row(0)?, &eligible, 5)?;
    assert!(after.is_empty());
    assert_eq!(within.len(), 5);
    println!("After: {} · Within: {}", after.len(), within.len());

    // ## 🧁 4 · Who gets the fourth place?
    // Float32 keeps the original coordinates. Int8 rounds each vector separately to signed bytes. Both return the original product IDs and a cosine score. More similar ↑ does not mean more likely to buy by that percentage.

    let small = packed.search_within(profiles.row(0)?, &eligible, 5)?;
    for (label, hits) in [("Float32", &within), ("Int8", &small)] {
        for (rank, &(id, score)) in hits.iter().enumerate() {
            println!("{label} · {} · {score:.5} · {id} · {}", rank + 1, names[id]);
        }
    }
    assert_eq!((within[3].0, within[4].0), (27, 74));
    assert_eq!((small[3].0, small[4].0), (74, 27));
    lab::bars(
        &run.join("index.svg"),
        "Product coordinates and lengths · bytes ↓",
        &[
            ("Float32", exact.storage_bytes() as f64),
            ("Int8", packed.storage_bytes() as f64),
        ],
        0,
    )?;

    // **Your turn:** Change `places` from 5 to 4. The Dolly Girl lunch bag now makes only one list. The chart counts index storage. The process also holds both indexes, purchase history and shopper profiles.

    {
        let places = 5;
        for index in [&exact, &packed] {
            let hits = index.search_within(profiles.row(0)?, &eligible, places)?;
            println!(
                "{places} places: {:?}",
                hits.iter().map(|p| p.0).collect::<Vec<_>>()
            );
        }
    }

    // **Why does the bag pass the cake stand?** Look at the shared words for each product. Each contribution is a pair of weights multiplied together and divided by the two vector lengths. Both scores fall after rounding. Which one falls further?

    {
        let terms = encoder.terms().collect::<Vec<_>>();
        let f32_index = SparseCosineIndex::new(text.clone())?;
        let i8_index = SparseCosineIndex::quantized(&text)?;
        for (index, list) in [(&f32_index, &within), (&i8_index, &small)] {
            let mut search = index.session(1, 1024)?;
            for &(id, expected) in &list[3..] {
                let score = search.explain(words.row(0)?, id, |term| {
                    println!(
                        "  {} {:+.6}",
                        terms[term.column as usize], term.contribution
                    );
                    Ok(())
                })?;
                assert_eq!(score.to_bits(), expected.to_bits());
                println!("{} · {:.6} · {}", id, score, names[id]);
            }
        }
    }

    // ## 🧾 5 · Request fifty, display five
    // Reuse one ID buffer. Check the shared prefix for every shopper. Now After starts from **fifty** global results, even when we display only five. How many of the fifty will survive for shopper 0?

    type Lists = Vec<Vec<u32>>;
    fn retrieve(
        index: &CosineIndex,
        queries: &Embeddings,
        active: &[usize],
        history: &CsrMatrix,
    ) -> anyhow::Result<[Lists; 2]> {
        let mut ids = Vec::with_capacity(active.len());
        let mut lists = [Lists::new(), Lists::new()];
        for (i, query) in queries.rows().enumerate() {
            unseen(active, history.row(i)?, &mut ids);
            let mut a = index.search(query, 50)?;
            a.retain(|(id, _)| ids.binary_search(id).is_ok());
            let b = index.search_within(query, &ids, 50)?;
            assert!(b.starts_with(&a));
            for (side, hits) in lists.iter_mut().zip([a, b]) {
                side.push(hits.iter().map(|h| h.0 as u32).collect());
            }
        }
        Ok(lists)
    }
    let float_lists = lab::timed("Float32 · both policies", || {
        retrieve(&exact, &profiles, &active, &history)
    })?;
    let int_lists = lab::timed("Int8 · both policies", || {
        retrieve(&packed, &profiles, &active, &history)
    })?;
    assert_eq!(float_lists[0][0].len(), 28);
    println!(
        "Shopper 0 · {} shared · {} extra",
        float_lists[0][0].len(),
        float_lists[1][0].len() - float_lists[0][0].len()
    );

    // ## 🧾 6 · Open the next 61 days
    // Shopper 0 bought nine distinct products. Open `shortlists.csv` and look for `bought_later = true`. After kept 28 suggestions and found one purchase. Within found three more. Even repeats and inactive products count in the denominator.

    let labels = log.labels_until(&log.before(304)?, 365)?;
    {
        let purchases = labels.row(0)?;
        assert_eq!(purchases.len(), 9);
        let mut csv = csv::Writer::from_path(run.join("shortlists.csv"))?;
        csv.write_record([
            "index",
            "rank",
            "item",
            "title",
            "cosine",
            "shared",
            "bought_later",
        ])?;
        for (name, index, lists) in [
            ("Float32", &exact, &float_lists),
            ("Int8", &packed, &int_lists),
        ] {
            let hits = index.search_within(profiles.row(0)?, &eligible, 50)?;
            let mut found = [0, 0];
            for (i, (id, score)) in hits.into_iter().enumerate() {
                assert_eq!(lists[1][0][i], id as u32);
                let shared = i < lists[0][0].len();
                let bought = purchases.iter().any(|&(p, _)| p == id as u32);
                if bought {
                    found[usize::from(!shared)] += 1;
                    println!("{name} · rank {} · {} · shared: {shared}", i + 1, names[id]);
                }
                csv.serialize((name, i + 1, id, &names[id], score, shared, bought))?;
            }
            assert_eq!(found, [1, 3]);
        }
        csv.flush()?;
    }

    // **Recall ↑** is the fraction of a buyer’s later purchases we found. Average that fraction over the 1,521 returning buyers. Display counts include all 3,351 shoppers. At which depth do the two policies differ more?

    let recall = {
        let mut bars = Vec::new();
        for (name, lists) in [("F32", &float_lists), ("Int8", &int_lists)] {
            for (policy, rows) in [("After", &lists[0]), ("Within", &lists[1])] {
                let report = report_recommendations(&labels, rows, &[5, 50])?;
                assert_eq!(report.ranking.positive_rows, 11_327);
                assert!(matches!(
                    report.ranking.metrics,
                    tabrivet::Metrics::Ranking {
                        groups: 3351,
                        skipped_zero_gain: 1830,
                        ..
                    }
                ));
                for (quality, reach) in report.ranking.at_k.iter().zip(report.exposure) {
                    let title = format!("{name} {policy} {}", quality.k);
                    println!(
                        "{title} · {} displayed · {} hits",
                        reach.returned, quality.hits
                    );
                    bars.push((title, quality.recall * 100.));
                }
            }
        }
        bars
    };
    lab::bars(
        &run.join("recall.svg"),
        "Mean buyer recall at 5 and 50 (%) ↑",
        &recall,
        3,
    )?;

    // ## 🏪 7 · What if everyone can buy the same products?
    // Allow repeats but keep the last-week rule. Give the whole batch one slice of 126 IDs. Collect up to five results per shopper, then stream the same answers in order. The output budget covers one vector header and five pairs per query.

    let shared_lists = {
        type Hit = (usize, f64);
        let bytes = profiles.shape().0 * (size_of::<Vec<Hit>>() + 5 * size_of::<Hit>());
        let lists = packed.search_batch_within(&profiles, &active, 5, bytes)?;
        let mut sent = 0;
        packed.search_each_within(&profiles, &active, 5, |i, hits| {
            assert_eq!(i, sent);
            assert_eq!(hits, lists[i]);
            sent += 1;
            Ok(())
        })?;
        assert_eq!(sent, lists.len());
        println!("{sent} identical lists · {bytes} logical bytes to collect them");
        lists
    };

    // **One row at a time:** Now keep the word vectors in [compressed sparse rows](../docs/csr-cosine.md). Only one query needs a full row of scratch space. Do any Int8 scores change?

    {
        let sparse = SparseCosineIndex::quantized(&text)?;
        let mut search = sparse.session(5, 1024)?;
        let mut checked = 0;
        search.search_each_within(&words, &active, |i, hits| {
            assert_eq!(i, checked);
            assert_eq!(hits.len(), shared_lists[i].len());
            for (&(id, score), &(other, dense)) in hits.iter().zip(&shared_lists[i]) {
                assert_eq!((id, score.to_bits()), (other, dense.to_bits()));
            }
            checked += 1;
            Ok(())
        })?;
        assert_eq!(checked, shared_lists.len());
        println!(
            "{checked} CSR lists matched every bit · {} reusable bytes",
            search.buffer_bytes()
        );
    }

    // **Next:** On the [2,877-product catalog](../docs/dense-filter.md#find-the-bag), how far down must you go to see the shopping bag? Product and shopper IDs are local to each extract.
    Ok(())
}
