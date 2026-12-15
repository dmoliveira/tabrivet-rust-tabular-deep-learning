//! Rank two diners without building a prediction vector for every venue.
//! First run `cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining`.
//! Then `cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors`.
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
    // Columns 0–2 hold the diner, venue and grade. Never score those IDs
    // or the grade. Check the remaining columns against the fitted schema.
    let schema = &model.profile().schema;
    ensure!(
        schema.features.is_empty() && csv.headers()?.iter().skip(3).eq(schema.categorical.iter()),
        "expected the eight restaurant features in recipe order"
    );
    let records = csv.records().collect::<csv::Result<Vec<_>>>()?;
    for query in records.chunk_by(|a, b| a[0] == b[0]).take(2) {
        let features: Vec<_> = query
            .iter()
            .map(|record| record.iter().skip(3).map(Some).collect::<Vec<_>>())
            .collect();
        let rows: Vec<_> = features.iter().map(|x| Row::new(&[], x)).collect();
        println!("Diner {} · {} venues", &query[0][0], rows.len());
        for hit in session.rank(&rows)? {
            println!("  Venue {} · {:.6}", &query[hit.index][1], hit.score);
        }
    }
    println!("Session buffers: {} bytes", session.buffer_bytes());
    Ok(())
}
