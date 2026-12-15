//! Rank two diners without building a prediction vector for every venue.
//! First run `cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining`.
//! Then `cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors`.
//! To try the wider input, train `examples/restaurants/venue.yaml` in a fresh directory.
use anyhow::{Context, Result, ensure};
use std::path::Path;
use tabrivet::{Backend, Predictor, Row};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("pass a restaurant model")?;
    let model = Predictor::load(Path::new(&path), Backend::Cpu)?;
    let mut session = model.rank_session(3)?;
    let mut csv = csv::Reader::from_path("examples/restaurants/validation.csv")?;
    // Both recipes start with eight attributes. Only the wider model uses
    // the venue ID as a feature. Neither gets the diner ID or the grade.
    let profile = model.profile();
    let schema = &profile.schema;
    let header = csv.headers()?;
    let mut columns = (3..header.len()).collect::<Vec<_>>();
    if schema
        .categorical
        .last()
        .is_some_and(|name| name == "venue")
    {
        columns.push(1);
    }
    ensure!(
        header.iter().take(3).eq(["diner", "venue", "rating"])
            && header.len() == 11
            && schema.features.is_empty()
            && columns.iter().map(|&j| &header[j]).eq(&schema.categorical),
        "expected the restaurant attributes and optional venue in recipe order"
    );
    println!(
        "Fitted channels: {} · numeric: {}",
        profile.inputs(),
        profile.numeric_width()
    );
    let records = csv.records().collect::<csv::Result<Vec<_>>>()?;
    for query in records.chunk_by(|a, b| a[0] == b[0]).take(2) {
        let mut features = Vec::with_capacity(query.len() * columns.len());
        for record in query {
            features.extend(columns.iter().map(|&j| Some(&record[j])));
        }
        let rows: Vec<_> = features
            .chunks_exact(columns.len())
            .map(|x| Row::new(&[], x))
            .collect();
        println!("Diner {} · {} venues", &query[0][0], rows.len());
        for hit in session.rank(&rows)? {
            println!("  Venue {} · {:.6}", &query[hit.index][1], hit.score);
        }
    }
    println!("Session buffers: {} bytes", session.buffer_bytes());
    Ok(())
}
