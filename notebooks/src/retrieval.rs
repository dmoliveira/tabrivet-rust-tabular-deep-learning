pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 📚 06 · Which books should we show?
    //
    // **Synthetic Bookshelf · `cargo notebooks retrieval`** · [Preference recipe](../examples/shelf/recommend.yaml)

    // ## 🧠 1 · Fit a preference model
    // A visit groups books that competed for attention. The same three readers return in later visits. The synthetic preferences make it easy to inspect the mechanics.

    use tabrivet::{Config, fit};
    let data = std::path::PathBuf::from("../examples/shelf");
    let config = Config::load(&data.join("recommend.yaml"))?;
    lab::settings!(config);
    let model = lab::timed("Fit preferences", || fit(&config, run.join("books")))?;
    println!("Features: {:?}", config.schema.categorical);

    // ## 🏆 2 · Pick two titles per reader
    // The candidate file has no labels. At serving time group by reader instead of historical visit. Higher scores come first within a reader.

    let choices = run.join("choices.csv");
    let candidates = data.join("candidates.csv");
    let count = model.recommend_csv(&candidates, &choices, 4, "reader", "title", 2)?;
    assert_eq!(count, 6);
    println!("{}", std::fs::read_to_string(&choices)?);

    // ## 🧩 3 · Export the hidden vectors
    // One vector represents the combination of reader, topic and format. The title is an identifier. Keep the embedding file with this particular model.

    let ada = [Some("Ada"), Some("science"), Some("print")];
    let vector = model.embed_mixed(&[], &ada)?;
    let rows = model.embed_csv(&candidates, &run.join("vectors.csv"), 4)?;
    println!("{} candidate rows × {} dimensions", rows, vector.len());
    assert_eq!((rows, vector.len()), (9, 16));

    // ## 🔎 4 · Find similar rows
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

    // **Discuss:** two titles have identical features. Stable ties preserve catalog order. Which extra features would help distinguish them? Compare only embeddings from the same fitted network.
    Ok(())
}
