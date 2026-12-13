//! Compare candidates for a given reader in one fitted representation.
use anyhow::Result;
use tabrivet::{Config, fit, ranking::neighbors};

fn main() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let config = Config::load("examples/shelf/recommend.yaml".as_ref())?;
    let model = fit(&config, dir.path().join("shelf"))?;
    let vector = |topic: &str, format: &str| {
        model.embed_mixed(&[], &[Some("Ada"), Some(topic), Some(format)])
    };
    let query = vector("science", "print")?;
    let titles = ["Reefs", "Pastel", "New World"];
    let catalog = [
        vector("science", "audio")?,
        vector("art", "print")?,
        vector("fiction", "audio")?,
    ];
    for (index, similarity) in neighbors(&query, catalog, 2)? {
        println!("{}: cosine {similarity:.3}", titles[index as usize]);
    }
    Ok(())
}
