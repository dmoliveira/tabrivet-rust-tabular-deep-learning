//! Compare candidates for a given reader in one fitted representation.
use anyhow::Result;
use tabrivet::{Config, Prediction, Row, fit, ranking::neighbors};

fn main() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let config = Config::load("examples/shelf/recommend.yaml".as_ref())?;
    let model = fit(&config, dir.path().join("shelf"))?;
    let query = model.embed_mixed(&[], &[Some("Ada"), Some("science"), Some("print")])?;
    let titles = ["Reefs", "Pastel", "New World"];
    let catalog = model.embed_batch(&[
        Row::new(&[], &[Some("Ada"), Some("science"), Some("audio")]),
        Row::new(&[], &[Some("Ada"), Some("art"), Some("print")]),
        Row::new(&[], &[Some("Ada"), Some("fiction"), Some("audio")]),
    ])?;
    // Reuse the raw vectors for preference scores as well as cosine search.
    let preferences = model.predict_embeddings(&catalog)?;
    for (index, similarity) in neighbors(&query, catalog.rows(), 2)? {
        let i = index as usize;
        let Prediction::Ranking { score } = preferences[i] else {
            anyhow::bail!("expected a ranking model")
        };
        println!(
            "{}: cosine {similarity:.3} · ranker score {score:.3}",
            titles[i]
        );
    }
    Ok(())
}
