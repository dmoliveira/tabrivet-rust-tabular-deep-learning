pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🧵 40 · Why recommend a doormat with a score of zero?
    //
    // **UCI Online Retail · 128 products · `cargo notebooks spool`** · [Data and license](../examples/README.md#recommend-products-from-earlier-purchases) · [Interactive word lists](../docs/inverted-cosine.md#follow-one-word)
    //
    // ![A wren pulls a thread through a spotted bag, a teapot and a doormat.](../docs/assets/inverted-cosine.webp)
    //
    // Read each product’s words, or follow each word to its products. Check every score, count repeated visits and find the first place where the words give us no reason to prefer one product over another.

    // ## 📅 1 · Turn the clock back to 1 October 2011
    // Keep the descriptions fixed before April. A sale in the previous seven days suggests a product is available. Day 304 itself is off limits.

    use std::{collections::BTreeSet, path::Path};
    use tabrivet::{baskets::PurchaseLog, features::Tfidf, ranking::SparseCosineIndex};
    let data = Path::new("../examples/retail");
    let mut names = Vec::new();
    for row in csv::Reader::from_path(data.join("catalog.csv"))?.deserialize() {
        let (id, name): (usize, String) = row?;
        assert_eq!(id, names.len());
        names.push(name);
    }
    let events = csv::Reader::from_path(data.join("events.csv"))?
        .deserialize::<(u32, u64, usize)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let mut shoppers = BTreeSet::new();
    let mut recent = BTreeSet::new();
    for &(day, shopper, item) in &events {
        if day < 304 {
            shoppers.insert(shopper);
            if day >= 297 {
                recent.insert(item);
            }
        }
    }
    let active: Vec<_> = recent.into_iter().collect();
    assert_eq!(
        (names.len(), active.len(), shoppers.len()),
        (128, 126, 3351)
    );

    // ## 🧺 2 · Make one profile from six earlier purchases
    // Weight the description of each product by the number of days shopper 9 bought it. Remove those products from the candidates, but keep their words in the query. Save a copy of this query for later cells.

    fn candidates(active: &[usize], past: &[(u32, f32)], ids: &mut Vec<usize>) {
        ids.clear();
        ids.extend(
            active
                .iter()
                .copied()
                .filter(|&id| past.binary_search_by_key(&(id as u32), |p| p.0).is_err()),
        );
    }
    let encoder = Tfidf::fit(&names, 16_384)?;
    let text = encoder.transform(&names)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let mut eligible = Vec::with_capacity(active.len());
    let query = {
        let mut reader = log.history_session(log.history_session_bytes())?;
        let mut profiles = text.product_session(text.product_session_bytes()?)?;
        let past = reader.row(304, 9);
        println!("(Product ID, purchase days): {past:?}");
        candidates(&active, past, &mut eligible);
        profiles.normalized_row(past)?.to_vec()
    };
    assert_eq!((eligible.len(), query.len()), (120, 26));

    // ## 🔁 3 · Turn the catalog around
    // A row maps a product to words. A **posting list** maps one word to product IDs and weights. Conversion consumes its input. Keep both layouts here so we can compare the answers. Int8 rounds each vector separately.

    let rows = SparseCosineIndex::new(text.clone())?;
    let codes = SparseCosineIndex::quantized(&text)?;
    let posts = SparseCosineIndex::new(text.clone())?.into_inverted(rows.inverted_bytes()?)?;
    let packed = SparseCosineIndex::quantized(&text)?.into_inverted(codes.inverted_bytes()?)?;
    for (a, b) in [(&rows, &posts), (&codes, &packed)] {
        assert_eq!(a.inverted_bytes()?, b.storage_bytes());
        println!(
            "{:?} · shared index bytes ↓ · rows {} → postings {}",
            a.precision(),
            a.storage_bytes(),
            b.storage_bytes()
        );
    }

    // **How much space per caller?** Count search buffers for 50 hits plus room for 126 eligible IDs. History and profile buffers are separate. The last cell reports the peak RAM of the whole process.

    let ids = size_of_val(active.as_slice());
    lab::bars(
        &run.join("space.svg"),
        "Top 50 · search and candidate bytes per caller ↓",
        &[
            ("F32 rows", (ids + rows.session_bytes(50)?) as f64),
            ("F32 postings", (ids + posts.session_bytes(50)?) as f64),
            ("Int8 rows", (ids + codes.session_bytes(50)?) as f64),
            ("Int8 postings", (ids + packed.session_bytes(50)?) as f64),
        ],
        0,
    )?;

    // ## 🧵 4 · Trace the 26 words
    // Visit every ID, including excluded products. Open `visits.csv` and find `cakestand`. Why do both IDs have `first = false`? Which one is eligible?

    let trace = {
        let terms = encoder.terms().collect::<Vec<_>>();
        let mut csv = csv::Writer::from_path(run.join("visits.csv"))?;
        csv.write_record(["step", "word", "item", "first", "eligible"])?;
        let mut seen = BTreeSet::new();
        let (mut visits, mut shared) = (0, 0);
        for (step, (j, products)) in posts.posting_lists(&query)?.enumerate() {
            let word = terms[j as usize];
            for &product in products {
                let first = seen.insert(product);
                let allowed = eligible.binary_search(&(product as usize)).is_ok();
                visits += 1;
                shared += usize::from(first && allowed);
                csv.serialize((step + 1, word, product, first, allowed))?;
            }
            println!("{word:12} · {visits} visits · {shared} distinct eligible products");
        }
        csv.flush()?;
        assert_eq!(posts.posting_counts(&query)?, (26, visits));
        assert_eq!((visits, seen.len(), shared), (101, 42, 36));
        [
            ("Visits", visits as f64),
            ("Distinct", seen.len() as f64),
            ("Eligible", shared as f64),
        ]
    };
    lab::bars(
        &run.join("trace.svg"),
        "Shopper 9 · cumulative counts",
        &trace,
        0,
    )?;

    // ## 🧾 5 · Who gets place 37?
    // These TF-IDF weights are positive. Only 36 eligible products share a word with the query. The remaining 84 tie at zero. Check that the 14 smallest IDs among them fill the list. Export both rankings to `scores.csv`.

    {
        let mut csv = csv::Writer::from_path(run.join("scores.csv"))?;
        csv.write_record(["precision", "rank", "item", "title", "cosine"])?;
        for (name, a, b) in [("Float32", &rows, &posts), ("Int8", &codes, &packed)] {
            let mut left = a.session(50, a.session_bytes(50)?)?;
            let mut right = b.session(50, b.session_bytes(50)?)?;
            let expected = left.search_within(&query, &eligible)?;
            let hits = right.search_within(&query, &eligible)?;
            assert_eq!((expected.len(), hits.len()), (50, 50));
            for (i, &(id, score)) in hits.iter().enumerate() {
                assert_eq!(
                    (id, score.to_bits()),
                    (expected[i].0, expected[i].1.to_bits())
                );
                csv.serialize((name, i + 1, id, &names[id], score))?;
            }
            let positive = hits.partition_point(|h| h.1 > 0.);
            assert_eq!((positive, hits[positive]), (36, (0, 0.)));
            let rest = eligible
                .iter()
                .copied()
                .filter(|id| !hits[..positive].iter().any(|h| h.0 == *id));
            assert!(
                hits[positive..]
                    .iter()
                    .copied()
                    .eq(rest.take(14).map(|id| (id, 0.)))
            );
        }
        csv.flush()?;
    }

    // **Your turn:** Change `rank` to 15, then 16. Which two items switch places? Read the signed word contributions. A cosine ↑ measures similarity, not purchase probability.

    {
        let rank = 37;
        assert!((1..=50).contains(&rank));
        let terms = encoder.terms().collect::<Vec<_>>();
        for index in [&posts, &packed] {
            let mut search = index.session(50, index.session_bytes(50)?)?;
            let (id, score) = search.search_within(&query, &eligible)?[rank - 1];
            println!("Rank {rank} · ID {id} · {score:.6} · {}", names[id]);
            let explained = search.explain(&query, id, |term| {
                println!(
                    "  {} {:+.6}",
                    terms[term.column as usize], term.contribution
                );
                Ok(())
            })?;
            assert_eq!(explained.to_bits(), score.to_bits());
        }
    }

    // ## 🔍 6 · How often do we fill a place with a zero?
    // Build a fresh query for each earlier shopper. Reuse the same buffers. Compare every Float32 score bit for bit. Count only places actually returned, even if fewer than 50 products are eligible.

    let zeros = {
        let mut reader = log.history_session(log.history_session_bytes())?;
        let mut profiles = text.product_session(text.product_session_bytes()?)?;
        let mut left = rows.session(50, rows.session_bytes(50)?)?;
        let mut right = posts.session(50, posts.session_bytes(50)?)?;
        let mut allowed = Vec::with_capacity(active.len());
        let depths = [5, 10, 20, 37, 50];
        let mut slots = [0; 5];
        let mut checked = 0;
        for &shopper in &shoppers {
            let history = reader.row(304, shopper);
            let profile = profiles.normalized_row(history)?;
            candidates(&active, history, &mut allowed);
            let a = left.search_within(profile, &allowed)?;
            let b = right.search_within(profile, &allowed)?;
            assert_eq!(a.len(), allowed.len().min(50));
            assert!(
                a.iter()
                    .map(|h| (h.0, h.1.to_bits()))
                    .eq(b.iter().map(|h| (h.0, h.1.to_bits())))
            );
            checked += b.len();
            let positive = b.partition_point(|h| h.1 > 0.);
            for (total, k) in slots.iter_mut().zip(depths) {
                *total += b.len().min(k).saturating_sub(positive);
            }
        }
        assert_eq!((checked, slots[4]), (167_415, 33_975));
        println!("{checked} identical results · {} zero scores", slots[4]);
        depths
            .into_iter()
            .zip(slots)
            .map(|(k, n)| (format!("Top {k}"), n as f64))
            .collect::<Vec<_>>()
    };
    lab::bars(
        &run.join("zeros.svg"),
        "Zero-score places across 3,351 shoppers ↓",
        &zeros,
        0,
    )?;

    // **What would you show?** Shortening the list loses places. Filling every place may recommend unrelated items. To find out what shoppers bought later, try [Trolley](trolley.ipynb). Compare [matched timings and RAM](../docs/inverted-cosine.md#when-does-the-switch-pay-off) before switching layouts.
    Ok(())
}
