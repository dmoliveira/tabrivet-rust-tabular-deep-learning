//! Retrieve a small set of products for a later ranker. Uses the bundled
//! Online Retail catalog by default. `cargo xtask retail --all-items`
//! prepares the larger catalog for `--data data/shopping/retail-full`.
use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};
use tabrivet::{ProcessMemory, features::Tfidf, matrix::CsrMatrix};

#[derive(Parser)]
struct Args {
    /// Folder containing the prepared catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Retain at most this many positive text similarities per shopper.
    #[arg(long, default_value_t = 10)]
    top_k: usize,
    /// Sparse product, streamed dense scores or a whole dense score matrix.
    #[arg(long, value_enum, default_value = "sparse")]
    method: Method,
    /// Optional new CSV of shopper, rank, item and cosine, best first.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Sparse,
    Stream,
    Dense,
}

// Each input event is one shopper–product–day. Shopper IDs in the prepared
// tables are assigned consecutively on first appearance, starting at zero.
fn histories(args: &Args, items: usize) -> Result<(CsrMatrix, Vec<Vec<u32>>)> {
    let mut past = Vec::<Vec<u32>>::new();
    let mut future = Vec::<Vec<u32>>::new();
    let mut previous = 0;
    for event in csv::Reader::from_path(args.data.join("events.csv"))?.deserialize() {
        let (day, shopper, item): (u32, usize, u32) = event?;
        ensure!(previous <= day && (item as usize) < items, "invalid event");
        previous = day;
        if day >= 304 {
            break; // leave October and November for the final test
        }
        if day < 243 {
            ensure!(shopper <= past.len(), "expected consecutive shopper IDs");
            if shopper == past.len() {
                past.push(Vec::new());
                future.push(Vec::new());
            }
            past[shopper].push(item);
        } else if let Some(labels) = future.get_mut(shopper) {
            labels.push(item); // returning shoppers only
        }
    }
    let history = CsrMatrix::from_sorted_rows(
        items,
        past.iter_mut().map(|visits| {
            visits.sort_unstable();
            visits
                .chunk_by(|a, b| a == b)
                .map(|days| (days[0] as usize, days.len() as f32))
        }),
    )?;
    for labels in &mut future {
        labels.sort_unstable();
        labels.dedup();
    }
    Ok((history, future))
}

fn evaluate(hits: &CsrMatrix, labels: &[Vec<u32>], k: usize) -> Result<Value> {
    let mut digest = Sha256::new();
    let mut seen = vec![false; hits.shape().1];
    let (mut eligible, mut matched, mut purchases, mut found, mut short) = (0usize, 0, 0, 0, 0);
    let mut recall = 0.;
    for (shopper, bought) in labels.iter().enumerate() {
        let row = hits.row(shopper)?;
        short += usize::from(row.len() < k);
        digest.update((row.len() as u32).to_le_bytes());
        for &(column, score) in row {
            digest.update(column.to_le_bytes());
            digest.update(score.to_le_bytes());
            seen[column as usize] = true;
        }
        if !bought.is_empty() {
            let count = row
                .iter()
                .filter(|p| bought.binary_search(&p.0).is_ok())
                .count();
            eligible += 1;
            matched += usize::from(count > 0);
            purchases += bought.len();
            found += count;
            recall += count as f64 / bought.len() as f64;
        }
    }
    ensure!(
        eligible > 0,
        "no validation purchases from returning shoppers"
    );
    Ok(json!({
        "eligible_shoppers": eligible, "shoppers_with_hit": matched,
        "hit_rate": matched as f64 / eligible as f64,
        "recall": recall / eligible as f64,
        "unique_purchases": purchases, "purchases_found": found,
        "lists_shorter_than_k": short,
        "distinct_items_returned": seen.iter().filter(|&&v| v).count(),
        "shortlist_sha256": hex::encode(digest.finalize()),
    }))
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!((1..=65_536).contains(&args.top_k), "top-k must be 1..65536");
    let start = Instant::now();
    let mut names = Vec::new();
    for record in csv::Reader::from_path(args.data.join("catalog.csv"))?.deserialize() {
        let (item, name): (usize, String) = record?;
        ensure!(item == names.len(), "expected catalog order");
        names.push(name);
    }
    let (history, labels) = histories(&args, names.len())?;
    // ANCHOR: profiles
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let budget = 64 << 20; // 64 MiB per output matrix
    let mut profiles = history.mul_sparse(&text, budget)?;
    profiles.normalize_rows();
    let words_to_items = text.transpose()?;
    // ANCHOR_END: profiles

    let search = Instant::now();
    // ANCHOR: search
    let k = args.top_k;
    let hits = match args.method {
        Method::Sparse => profiles.mul_sparse_top_k(&words_to_items, k, budget)?,
        Method::Stream => profiles.mul_dense_top_k(&words_to_items.to_dense(budget)?, k, budget)?,
        Method::Dense => profiles
            .mul_dense(&words_to_items.to_dense(budget)?, budget)?
            .to_sparse_top_k(k, budget)?,
    };
    // ANCHOR_END: search
    let search_seconds = search.elapsed().as_secs_f64();
    let validation = evaluate(&hits, &labels, k)?;
    let ranked = |shopper| -> Result<_> {
        let mut row = hits.row(shopper)?.to_vec();
        // CSR is in column order. A stable sort breaks score ties by item ID.
        row.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(row)
    };
    if let Some(path) = &args.output {
        let parent = path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(".".as_ref());
        let file = tempfile::NamedTempFile::new_in(parent)?;
        let mut csv = csv::Writer::from_writer(file);
        csv.write_record(["shopper", "rank", "item", "cosine"])?;
        for shopper in 0..hits.shape().0 {
            for (i, (item, cosine)) in ranked(shopper)?.into_iter().enumerate() {
                csv.serialize((shopper, i + 1, item, cosine))?;
            }
        }
        csv.into_inner()?.persist_noclobber(path)?;
    }
    let first: Vec<_> = ranked(0)?
        .into_iter()
        .take(3)
        .map(|(item, score)| json!({"item": item, "name": names[item as usize], "cosine": score}))
        .collect();
    let memory = ProcessMemory::capture();
    let report = json!({
        "method": args.method, "top_k": k, "validation_days": [243, 304],
        "history": history.summary(), "items": text.summary(),
        "profiles": profiles.summary(), "candidates": hits.summary(),
        "validation": validation, "first_shopper": first,
        "search_seconds": search_seconds, "total_seconds": start.elapsed().as_secs_f64(),
        "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
