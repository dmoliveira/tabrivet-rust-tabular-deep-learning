//! Compare two ways to retrieve titles from the same six-row catalog.
//! Run `cargo run --locked --no-default-features --example story_search`.
use anyhow::Result;
use tabrivet::text::{SearchIndex, SearchMethod, SearchOptions};

fn titles(csv: &str) -> Result<Vec<String>> {
    Ok(csv::Reader::from_reader(csv.as_bytes())
        .deserialize::<String>()
        .collect::<Result<_, _>>()?)
}

fn main() -> Result<()> {
    let catalog = titles(include_str!("harbor/catalog.csv"))?;
    let queries = titles(include_str!("harbor/queries.csv"))?;
    let settings: SearchOptions = serde_saphyr::from_str(include_str!("harbor/search.yaml"))?;

    for method in [SearchMethod::default(), settings.method] {
        // ANCHOR: search
        let index = SearchIndex::new(&catalog, method, settings.max_index_bytes)?;
        let mut session = index.session();
        println!("{method:?} · {} index bytes", index.storage_bytes());
        for query in &queries {
            let hits = session.search(query, settings.k)?;
            println!("{query} → {} matches", hits.len());
            for &(id, score) in hits {
                println!("  {score:.6} · {}", catalog[id as usize]);
            }
        }
        // ANCHOR_END: search
        // Hide the first match before selecting, so another can take its place.
        let first = session.search(&queries[0], 1)?[0].0;
        let remaining = session.search_excluding(&queries[0], &[first], settings.k)?;
        println!("Without #{first}: {remaining:?}");

        // ANCHOR: within
        let available = [1, 3, 4];
        let hits = session.search_within("Harbor lighthouse", &available, 2)?;
        assert_eq!((hits[0].0, hits[1].0), (1, 3));
        for &(id, score) in hits {
            println!("Available: {score:.6} · {}", catalog[id as usize]);
        }
        // ANCHOR_END: within

        // ANCHOR: save
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("headlines.safetensors");
        let saved = index.save(&path)?;
        let (reopened, info) = SearchIndex::load_with_info(&path, settings.max_index_bytes)?;
        assert_eq!(saved.content_sha256, info.content_sha256);
        let mut other = reopened.session();
        for query in &queries {
            assert_eq!(
                other.search(query, settings.k)?,
                session.search(query, settings.k)?
            );
        }
        println!(
            "{} bytes on disk · all queries matched",
            info.artifact_bytes
        );
        // ANCHOR_END: save
    }
    Ok(())
}
