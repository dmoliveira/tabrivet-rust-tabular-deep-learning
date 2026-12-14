//! Compare candidates for a given reader in one fitted representation.
use anyhow::Result;
use tabrivet::{Config, Prediction, Row, fit, ranking::CosineIndex};

fn main() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let config = Config::load("examples/shelf/recommend.yaml".as_ref())?;
    let model = fit(&config, dir.path().join("shelf"))?;
    let queries = model.embed_batch(&[
        Row::new(&[], &[Some("Ada"), Some("science"), Some("print")]),
        Row::new(&[], &[Some("Ada"), Some("fiction"), Some("audio")]),
    ])?;
    let titles = ["Reefs", "Pastel", "New World"];
    let catalog = model.embed_batch(&[
        Row::new(&[], &[Some("Ada"), Some("science"), Some("audio")]),
        Row::new(&[], &[Some("Ada"), Some("art"), Some("print")]),
        Row::new(&[], &[Some("Ada"), Some("fiction"), Some("audio")]),
    ])?;
    // Reuse the raw vectors for preference scores as well as cosine search.
    let preferences = model.predict_embeddings(&catalog)?;
    let books = CosineIndex::from_embeddings(catalog)?;
    for (q, matches) in books.search_batch(&queries, 2, 1024)?.iter().enumerate() {
        println!("Query {} · closest books", q + 1);
        for &(i, similarity) in matches {
            let Prediction::Ranking { score } = preferences[i] else {
                anyhow::bail!("expected a ranking model")
            };
            println!(
                "{}: cosine {similarity:.3} · ranker score {score:.3}",
                titles[i]
            );
        }
    }
    // Build a “similar books” link for each title without matching itself.
    books.related_each(1, |i, hits| {
        let (j, similarity) = hits[0];
        println!("{} → {}: cosine {similarity:.3}", titles[i], titles[j]);
        Ok(())
    })
}
