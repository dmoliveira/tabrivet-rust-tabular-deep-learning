//! `cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/ensemble.yaml --run runs/venues`
//! `cargo run --no-default-features --example ensemble_session -- runs/venues/trial-001`
use anyhow::{Context, Result, ensure};
use std::path::PathBuf;
use tabrivet::{Ensemble, Row};

fn main() -> Result<()> {
    let trial = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("pass a restaurant trial directory")?,
    );
    let paths = [42, 7, 123].map(|seed| trial.join(format!("seed-{seed}/best.safetensors")));
    let models = Ensemble::load(&paths)?;
    let mut input = csv::Reader::from_path("examples/restaurants/validation.csv")?;
    let schema = &models.profile().schema;
    let header = input.headers()?;
    ensure!(
        header.iter().take(3).eq(["diner", "venue", "rating"])
            && header.len() == 11
            && schema.features.is_empty()
            && header.iter().skip(3).eq(&schema.categorical),
        "expected the eight restaurant attributes in recipe order"
    );
    // Use this small file to simulate separate requests in original order.
    // The network never sees diner IDs, venue IDs or grades.
    let records = input.records().collect::<csv::Result<Vec<_>>>()?;
    let mut out = csv::Writer::from_writer(std::io::stdout().lock());
    out.write_record(["group", "rank", "item", "score"])?;
    // ANCHOR: session
    let mut session = models.rank_session(3)?;
    for query in records.chunk_by(|a, b| a[0] == b[0]) {
        let features: Vec<_> = query
            .iter()
            .flat_map(|r| r.iter().skip(3).map(Some))
            .collect();
        let (attributes, _) = features.as_chunks::<8>();
        let rows: Vec<_> = attributes.iter().map(|x| Row::new(&[], x)).collect();
        let diner = &query[0][0];
        for (rank, hit) in session.rank(&rows)?.iter().enumerate() {
            let venue = &query[hit.index][1];
            out.serialize((diner, rank + 1, venue, hit.score))?;
        }
    }
    // ANCHOR_END: session
    out.flush()?;
    eprintln!("Session buffers: {} bytes", session.buffer_bytes());
    Ok(())
}
