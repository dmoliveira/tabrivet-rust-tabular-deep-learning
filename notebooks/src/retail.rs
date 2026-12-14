pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🛒 09 · Which products will shoppers buy next?
    //
    // **UCI Online Retail · 128 products · `cargo notebooks retail`**
    //
    // ![Purchases flow through a sparse matrix into a ranked shortlist](../docs/assets/retail.webp)
    //
    // Combine purchase history with product descriptions. Compare RankNet with three simple rules on the **same** candidates. [Data and license](../examples/README.md#recommend-products-from-earlier-purchases) · [YAML](../examples/retail/ranking.yaml)

    // ## 🔤 1 · Encode product descriptions
    // Freeze the catalog before April 2011. **TF-IDF** gives a word less weight when it occurs in many descriptions. Count terms, normalize each row and keep absent terms as implicit zeros.

    use tabrivet::baskets::{PurchaseLog, Split};
    use tabrivet::{Config, Metrics, features::Tfidf, fit};
    let source = std::path::PathBuf::from("../examples/retail");
    let mut names = Vec::new();
    for record in csv::Reader::from_path(source.join("catalog.csv"))?.deserialize() {
        let (item, name): (usize, String) = record?;
        assert_eq!(item, names.len());
        names.push(name);
    }
    let encoder = Tfidf::fit(&names, 1024)?;
    let text = encoder.transform(&names)?;
    println!("{} products × {} terms", names.len(), encoder.terms().len());
    println!("{} → {:?}", names[0], text.row(0)?);

    // ## 🧮 2 · Inspect the sparse purchase matrix
    // Each event is `(day, shopper, item)`. The snapshot before day 243 uses purchases through July. Multiple purchases of the same item on one day count once. **Density** is the share of nonzero cells. The chart measures matrix buffers alone.

    let events = csv::Reader::from_path(source.join("events.csv"))?
        .deserialize::<(u32, u64, usize)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let log = PurchaseLog::from_sparse(text, events)?;
    let summary = log.before(243)?.history().summary();
    println!(
        "{} shoppers × {} products · {} nonzeros · {:.2}% density",
        summary.rows,
        summary.columns,
        summary.nonzero,
        100. * summary.density
    );
    lab::bars(
        &run.join("storage.svg"),
        "Purchase matrix · KiB ↓",
        &[
            ("Dense", summary.dense_bytes as f64 / 1024.),
            ("Sparse", summary.sparse_bytes as f64 / 1024.),
        ],
        1,
    )?;

    // ## 🗓️ 3 · Build features strictly before each window
    // Use prior buyer counts, recent popularity, purchase frequency, basket breadth, text cosine and co-purchases. The shopper profile is a weighted sum of item vectors. **Never** use purchases from the label window as inputs.
    //
    // | Stage | History ends | Predict |
    // | --- | --- | --- |
    // | Fit one model on two windows | March / May | April–May / June–July |
    // | Select epoch | July | August–September |
    // | Final test | September | October–November |

    let train = run.join("train.csv");
    let valid = run.join("validation.csv");
    let windows = [121..182, 182..243];
    let training = log.write_csv(&train, &windows, Split::Train)?;
    let august = 243..304;
    let validation = log.write_csv(&valid, std::slice::from_ref(&august), Split::Evaluate)?;
    println!(
        "{} train rows · {} validation rows",
        training.content.rows(),
        validation.content.rows()
    );
    assert_eq!(training.content.rows(), 241_152);

    // ## 🧠 4 · Train RankNet
    // Each query ranks all 128 items for one shopper at one cutoff. A training query needs two different labels. Validation and test keep every prior shopper. Copy the recipe next to the generated tables so its paths work in the CLI too.

    let recipe = run.join("ranking.yaml");
    std::fs::copy(source.join("ranking.yaml"), &recipe)?;
    let config = Config::load(&recipe)?;
    lab::settings!(config);
    println!("Inputs: {:?}", config.schema.features);
    let model = lab::timed("Fit + load best epoch", || fit(&config, run.join("ranker")))?;
    let selected = model.evaluate(&valid, 128)?;
    println!(
        "Validation NDCG@10 ↑ · repeats {:.4} · RankNet {:.4}",
        1. - validation.repeats.score(),
        1. - selected.score()
    );

    // ### 🔀 Which similarities does this ranker use?
    // On **validation**, move the text score, the shared-buyer score or both together between products for the **same shopper**. We keep the model and the purchases fixed. Each group uses the same ten shuffles.

    let groups = lab::timed("Compare three groups × 10 shuffles", || {
        model.grouped_permutation_importance(
            &valid,
            128,
            tabrivet::PermutationOptions {
                repeats: 10,
                ..Default::default()
            },
            &[
                &["similarity"],
                &["co_purchase"],
                &["similarity", "co_purchase"],
            ],
        )
    })?;
    assert_eq!(groups.baseline, selected);
    let mut scores = vec![("Original", 1. - selected.score())];
    for group in &groups.groups {
        let name = match group.features.join(",").as_str() {
            "similarity" => "Text",
            "co_purchase" => "Shared buyers",
            _ => "Both",
        };
        println!("{name:14} mean NDCG drop: {:.4}", group.loss_increase);
        scores.push((name, 1. - selected.score() - group.loss_increase));
    }
    lab::bars(
        &run.join("shuffles.svg"),
        "Validation · mean NDCG@10 after shuffling ↑",
        &scores,
        4,
    )?;

    // Moving both scores together reduced NDCG@10 from **0.5131 to 0.4493**. That measures what this model relies on. To decide whether to drop a feature, [train again without it](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/retail.html#which-features-helped).

    // ## 📊 5 · Freeze the recipe and check October–November
    // **NDCG@10 ↑** rewards putting purchases near the top. Ideal = 1. Zero-gain shoppers are reported but skipped by every method. Absence of purchase does not establish dislike.

    let test = run.join("test.csv");
    let october = 304..365;
    let cutoffs = [1, 3, 5, 10];
    let rules = log.write_csv_with_report(&test, &[october], Split::Evaluate, &cutoffs)?;
    let report = model.ranking_report(&test, 128, &cutoffs)?;
    if let Metrics::Ranking {
        groups,
        skipped_zero_gain,
        ..
    } = &report.metrics
    {
        println!(
            "{} of {groups} shoppers bought a catalog item · {skipped_zero_gain} skipped",
            groups - skipped_zero_gain
        );
        for baseline in [&rules.popularity, &rules.repeats, &rules.content] {
            assert_eq!(report.metrics.rows(), baseline.metrics.rows());
            assert_eq!(report.positive_rows, baseline.positive_rows);
            assert!(
                matches!(&baseline.metrics, Metrics::Ranking { groups: n, skipped_zero_gain: z, .. }
                if n == groups && z == skipped_zero_gain)
            );
        }
    }
    lab::bars(
        &run.join("quality.svg"),
        "Test · NDCG@10 ↑",
        &[
            ("Popularity", 1. - rules.popularity.metrics.score()),
            ("Repeats", 1. - rules.repeats.metrics.score()),
            ("Text profile", 1. - rules.content.metrics.score()),
            ("RankNet", 1. - report.metrics.score()),
        ],
        4,
    )?;

    // ## 📏 6 · Three slots or ten?
    // **Hit rate ↑** asks how many eligible shoppers get at least one match. **Precision ↑** asks what share of the recommended list they bought. **Recall ↑** asks what share of their purchases we found. Compute each per shopper, then average.
    //
    // Compare the same two models at every length. Which one reaches more shoppers at three slots? Does the answer change at ten?

    let mut rates = Vec::new();
    println!("RankNet · k   shoppers hit   precision   recall");
    for (net, repeat) in report.at_k.iter().zip(&rules.repeats.at_k) {
        println!(
            "{:>11}   {:>12}   {:>8.1}%   {:>5.1}%",
            net.k,
            net.groups_with_hit,
            100. * net.precision,
            100. * net.recall
        );
        rates.push((format!("Repeats@{}", net.k), 100. * repeat.hit_rate));
        rates.push((format!("RankNet@{}", net.k), 100. * net.hit_rate));
    }
    lab::bars(
        &run.join("shortlists.svg"),
        "Test · hit rate (%) ↑",
        &rates,
        1,
    )?;

    // Repeats reached more shoppers at three, while RankNet found more purchases in total. At ten, RankNet led on both counts. Choose the list size and metric on **validation**, before opening the test period.

    // ## 🔎 7 · Read a shortlist and time the model
    // Recreate October 1 without future labels. Display the first shopper's top three. **p99 ↓** measures the slow end of encoded-batch scoring. **Rows/s ↑** includes CSV input. Neither includes top-k sorting.

    let ranked = run.join("ranked.csv");
    let candidates = run.join("candidates.csv");
    log.before(304)?.candidates_csv(&candidates)?;
    let count = model.recommend_csv(&candidates, &ranked, 128, "query", "item", 3)?;
    assert_eq!(count, 3 * 3351);
    for record in csv::Reader::from_path(&ranked)?.records().take(3) {
        let row = record?;
        println!("{} · {}", &row[1], names[row[2].parse::<usize>()?]);
    }
    let timing = model.benchmark(&test, 128, 3)?;
    println!(
        "128 rows · p99 {:.2} µs ↓ · {:.0} rows/s ↑",
        timing.p99_us, timing.rows_per_second
    );

    // **Try next:** remove `co_purchase` and compare three seeds on validation. A small gain on one season may disappear in another. Keep the held-out window out of that decision.
    Ok(())
}
