pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 📚 06 · Which books should we show?
    //
    // **Synthetic Bookshelf · `cargo notebooks retrieval`** · [Preference recipe](../examples/shelf/recommend.yaml)

    // ## 📖 1 · What changed in the new candidates?
    // Compare formats before fitting. The new rows need no labels. **Total variation (TV)** measures changes in shares: 0% for identical proportions and 100% for no overlap. Could TV be positive even if all formats are familiar?

    use tabrivet::{Config, data::describe_csv, fit};
    let data = std::path::PathBuf::from("../examples/shelf");
    let config = Config::load(&data.join("recommend.yaml"))?;
    let candidates = data.join("candidates.csv");
    lab::settings!(config);
    let report = lab::timed("Check candidates", || {
        describe_csv(&config.schema, &config.data.train, &candidates, &[])
    })?;
    lab::category_shift!(&run.join("candidates.svg"), report)?;

    // Audio rose from **19/40** training rows to **6/9** candidates. Print and braille lost share. The total increase is **19.17 percentage points**, even though no format is new.

    // ## 🧠 2 · Fit a preference model
    // A visit groups books that competed for attention. The same three readers return in later visits. The synthetic preferences make it easy to inspect the mechanics.

    let model = lab::timed("Fit preferences", || fit(&config, run.join("books")))?;
    println!("Features: {:?}", config.schema.categorical);

    // ## 🏆 3 · Pick two titles per reader
    // The candidate file has no labels. At serving time group by reader instead of historical visit. Higher scores come first within a reader.

    let choices = run.join("choices.csv");
    let count = model.recommend_csv(&candidates, &choices, 4, "reader", "title", 2)?;
    assert_eq!(count, 6);
    println!("{}", std::fs::read_to_string(&choices)?);

    // ## 🧩 4 · Export the hidden vectors
    // One vector represents the combination of reader, topic and format. The title is an identifier. Keep the embedding file with this particular model.

    let ada = [Some("Ada"), Some("science"), Some("print")];
    let vector = model.embed_mixed(&[], &ada)?;
    let rows = model.embed_csv(&candidates, &run.join("vectors.csv"), 4)?;
    println!("{} candidate rows × {} dimensions", rows, vector.len());
    assert_eq!((rows, vector.len()), (9, 16));

    // ## 🔎 5 · Find similar rows
    // Which rows look like this query? **Cosine similarity ↑** measures how closely two vectors point in the same direction. Higher means more similar, with a maximum of 1. This is a different question from which books Ada prefers.

    let matches = model.neighbors_csv(
        &data.join("query.csv"),
        &data.join("catalog.csv"),
        "title",
        3,
        2,
    )?;
    assert_eq!(matches.len(), 3);
    let nearest = matches
        .iter()
        .map(|m| (m.item.clone(), m.cosine))
        .collect::<Vec<_>>();
    lab::bars(
        &run.join("neighbors.svg"),
        "Ada · closest catalog vectors · cosine ↑",
        &nearest,
        4,
    )?;

    // Two titles have identical features. Stable ties preserve catalog order. Which extra features would help distinguish them? Compare only embeddings from the same fitted network.

    // ## 🧪 6 · What does pooling hide?
    // Try four values of `min_frequency` on a **copy** of the schema. Formats with fewer training rows than the minimum share one input. Add two hypothetical candidates to a separate file: one ebook and one blank. Neither should join the rare group.

    let extra = run.join("extra.csv");
    let rows = std::fs::read_to_string(&candidates)?;
    let additions = "Ada,Reeds,fiction,ebook\nKai,The Sky,science,";
    std::fs::write(&extra, format!("{}\n{additions}\n", rows.trim_end()))?;
    println!("{}", std::fs::read_to_string(&extra)?);

    // Training contains **20 print**, **19 audio** and **1 braille** row. Predict which formats will share an input at a minimum of 20, then compare the two TV columns. Each call below reads the two small CSVs once.

    let mut audit = csv::Writer::from_path(run.join("formats.csv"))?;
    let fields = "batch,minimum,rows,train_rare,rare,missing,unseen,raw,encoded";
    audit.write_record(fields.split(','))?;
    let mut schema = config.schema.clone();
    for (batch, file) in [
        ("candidates", &candidates),
        ("validation", &config.data.validation),
        ("extra", &extra),
    ] {
        for minimum in [1, 2, 20, 21] {
            schema.min_frequency = Some(minimum);
            let inputs = describe_csv(&schema, &config.data.train, file, &[])?;
            let c = inputs
                .categorical
                .iter()
                .find(|c| c.name == "format")
                .unwrap();
            let raw = c.shift.total_variation;
            let encoded = c.shift.encoded_total_variation;
            println!(
                "{batch:11} min {minimum:2} · TV {:.2}% → {:.2}%",
                100. * raw,
                100. * encoded
            );
            audit.serialize((
                batch,
                minimum,
                inputs.comparison.rows,
                c.train_rare,
                c.comparison_rare,
                c.comparison_missing,
                c.comparison_unseen,
                raw,
                encoded,
            ))?;
        }
    }
    audit.flush()?;

    // At **21** even print (20 rows) is pooled. The original candidates' encoded TV drops to zero because the encoder can no longer tell formats apart. The ebook and blank remain visible in the extra batch. [Explore the 12 comparisons](../docs/analysis.md#what-does-pooling-hide). The fitted model above still uses the recipe's minimum of **2**.
    Ok(())
}
