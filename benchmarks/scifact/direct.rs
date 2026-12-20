//! Direct BM25 on original title + abstract pairs, using a larger input bound.
use anyhow::{Result, ensure};
use serde_json::json;
use std::{io, time::Instant};
use tabrivet::text::{SearchIndex, SearchMethod};

fn main() -> Result<()> {
    let (docs, queries): (Vec<String>, Vec<String>) = serde_json::from_reader(io::stdin().lock())?;
    let start = Instant::now();
    let index = SearchIndex::try_new_with_document_limit(
        docs.iter().map(Ok),
        SearchMethod::Bm25 { k1: 1.2, b: 0.75 },
        128 << 20,
        16 << 10,
    )?;
    let build_ns = start.elapsed().as_nanos();
    let mut session = index.session();
    let mut rankings = Vec::new();
    let mut times = Vec::new();
    for pass in 0..=3 {
        for (i, query) in queries.iter().enumerate() {
            let start = Instant::now();
            let hits = session.search(query, 100)?;
            let ns = start.elapsed().as_nanos();
            if pass == 0 {
                rankings.push(hits.to_vec());
            } else {
                times.push(ns);
                ensure!(hits == rankings[i], "unstable ranking");
            }
        }
    }
    let bits: Vec<Vec<_>> = rankings
        .iter()
        .map(|row| {
            row.iter()
                .map(|&(id, score)| (id, score.to_bits()))
                .collect()
        })
        .collect();
    let report = json!({
        "build_ns": build_ns, "query_ns": times, "index_bytes": index.storage_bytes(),
        "terms":index.terms().len(), "rankings": bits
    });
    serde_json::to_writer(io::stdout().lock(), &report)?;
    Ok(())
}
