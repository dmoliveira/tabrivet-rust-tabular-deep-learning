//! Compare candidates for a given reader in one fitted representation.
use anyhow::Result;
use tabrivet::{Config, Row, fit, ranking::neighbors};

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
    for (index, similarity) in neighbors(&query, catalog.rows(), 2)? {
        println!("{}: cosine {similarity:.3}", titles[index as usize]);
    }
    Ok(())
}
