//! Label-free worker; see replay.py for the pinned input and independent check.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{collections::HashMap, io, time::Instant};
use tabrivet::text::{SearchIndex, SearchMethod};

fn main() -> Result<()> {
    let (codes, docs, queries): (HashMap<String, String>, Vec<String>, Vec<String>) =
        serde_json::from_reader(io::stdin().lock())?;
    let encode = |text: &str, document: bool| -> Result<String> {
        let mut out = String::new();
        for word in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
        {
            if let Some(code) = codes.get(&word.to_lowercase()) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(code);
            } else {
                ensure!(!document, "missing corpus word");
            }
        }
        Ok(out)
    };
    let start = Instant::now();
    let index = SearchIndex::try_new(
        docs.iter().map(|d| encode(d, true)),
        SearchMethod::Bm25 { k1: 1.2, b: 0.75 },
        128 << 20,
    )?;
    let build_ns = start.elapsed().as_nanos();
    ensure!(index.terms().len() == codes.len(), "vocabulary mismatch");
    let mut session = index.session();
    let mut rankings = Vec::new();
    let mut times = Vec::new();
    for pass in 0..=3 {
        for (i, query) in queries.iter().enumerate() {
            let start = Instant::now();
            let hits = session.search(&encode(query, false)?, 100)?;
            let ns = start.elapsed().as_nanos();
            if pass == 0 {
                rankings.push(hits.to_vec());
            } else {
                times.push(ns);
                ensure!(hits == rankings[i], "unstable ranking");
            }
        }
    }
    let bits: Vec<_> = rankings
        .iter()
        .map(|row| {
            row.iter()
                .map(|&(id, score)| (id, score.to_bits()))
                .collect::<Vec<_>>()
        })
        .collect();
    let report: Value = json!({
        "build_ns": build_ns, "query_ns": times, "index_bytes": index.storage_bytes(),
        "rankings": bits
    });
    serde_json::to_writer(io::stdout().lock(), &report)?;
    Ok(())
}
