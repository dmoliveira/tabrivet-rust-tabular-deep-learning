//! Three readers and two buckets: which readers will the ranker treat alike?
use anyhow::Result;
use tabrivet::{Config, fit};

fn main() -> Result<()> {
    let mut config = Config::load("examples/shelf/recommend.yaml".as_ref())?;
    config.schema.hash_buckets.insert("reader".into(), 2);
    let dir = tempfile::tempdir()?;
    let model = fit(&config, dir.path().join("books"))?;
    let readers = &model.profile().vocabularies[0];
    println!(
        "{} occupied buckets, {} input channels",
        readers.observed_levels(),
        readers.width()
    );
    for name in ["Ada", "Kai", "Mei"] {
        // Send the original name, even when you already know its bucket.
        let row = [Some(name), Some("science"), Some("print")];
        let score = model.predict_mixed(&[], &row)?;
        println!(
            "{name}: bucket {:?}, slot {:?}, {score:?}",
            readers.bucket(name),
            readers.id(Some(name))
        );
    }
    Ok(())
}
