//! Compare link limits on one frozen purchase window. Build once and prune,
//! or rebuild at every limit to check the graph and recommendation digests.
#[path = "retail/checksum.rs"]
mod checksum;
#[path = "retail/counts.rs"]
mod counts;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    ProcessMemory, features::Bm25Params, matrix::CsrMatrix, ranking::report_recommendations,
};

const BUDGET: usize = 64 << 20;
const POOL: usize = 50;

#[derive(Parser)]
#[command(about = "Try smaller product graphs on the same validation shoppers")]
struct Args {
    /// Directory containing catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Read only events.csv. Give the full width, including unsold products.
    #[arg(long)]
    products: Option<usize>,
    /// Limit raw CSV records, including duplicates (default: u32::MAX).
    #[arg(long, value_name = "ROWS")]
    max_events: Option<u32>,
    /// Combined logical limit for shopper IDs, purchase counts and later labels.
    #[arg(long, default_value_t = BUDGET)]
    window_bytes: usize,
    /// Up to 64 distinct limits, evaluated from largest to smallest.
    #[arg(long, default_value = "50,20,10,5,1", value_delimiter = ',',
        value_parser = clap::value_parser!(u32).range(1..=65_536))]
    links: Vec<u32>,
    /// Weight each pair by buyer cosine, peer votes or BM25 on purchase days.
    #[arg(long, value_enum, default_value = "votes")]
    method: Method,
    /// Reuse the preceding graph or independently build each one.
    #[arg(long, value_enum, default_value = "reuse")]
    strategy: Strategy,
    /// Include checksums, matrix sizes and every validation metric.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Cosine,
    Votes,
    Bm25,
}

#[derive(Clone, Copy, ValueEnum, serde::Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Strategy {
    Rebuild,
    Reuse,
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    args.links.sort_unstable_by(|a, b| b.cmp(a));
    ensure!(
        (1..=64).contains(&args.links.len()) && args.links.windows(2).all(|w| w[0] != w[1]),
        "provide 1–64 different link limits"
    );
    let start = Instant::now();
    let products = match args.products {
        Some(width) => width,
        None => counts::names(&args.data)?.len(),
    };
    let window =
        counts::load(&args.data, products, args.max_events)?.window(243..304, args.window_bytes)?;
    let history = &window.history;
    let mut steps = Vec::new();
    let mut graph_seconds = Vec::new();
    if !args.json {
        println!("{products} products · Aug–Sep validation · up to 50 candidates");
        println!("Links   CSR bytes ↓   Recall@50 ↑   NDCG@10 ↑   Distinct@10   Graph ms ↓");
    }
    let mut previous: Option<CsrMatrix> = None;
    for k in args.links.into_iter().map(|value| value as usize) {
        let timer = Instant::now();
        // ANCHOR: step
        let graph = match previous.take() {
            Some(larger) => larger.top_k(k, BUDGET)?,
            None => match args.method {
                Method::Cosine => history.presence_neighbors(k, 1, BUDGET)?,
                Method::Votes => history.peer_votes(k, BUDGET)?,
                Method::Bm25 => history.bm25_neighbors(k, Bm25Params::default(), BUDGET)?,
            },
        };
        // ANCHOR_END: step
        let seconds = timer.elapsed().as_secs_f64();
        let pool = history.mul_sparse_top_k(&graph, POOL, BUDGET)?;
        let scores = report_recommendations(&window.labels, pool.ranked_columns(), &[10, POOL])?;
        if args.json {
            graph_seconds.push(seconds);
            steps.push(json!({
                "links": k, "graph": graph.summary(), "candidates": pool.summary(),
                "graph_sha256": checksum::digest(&graph, None)?,
                "candidates_sha256": checksum::digest(&pool, None)?,
                "validation": scores.ranking, "exposure": scores.exposure,
            }));
        } else {
            println!(
                "{k:>5} {:>13} {:>12.2}% {:>11.5} {:>13} {:>12.3}",
                graph.summary().sparse_bytes,
                100. * scores.ranking.at_k[1].recall,
                scores.ranking.at_k[0].ndcg,
                scores.exposure[0].distinct_items,
                seconds * 1000.
            );
        }
        if args.strategy == Strategy::Reuse {
            previous = Some(graph);
        }
    }
    let memory = ProcessMemory::capture();
    let total_seconds = start.elapsed().as_secs_f64();
    if args.json {
        let report = json!({
            "strategy": args.strategy, "method": args.method, "validation_days": [243, 304],
            "history": history.summary(), "pool": POOL, "steps": steps,
            "graph_seconds": graph_seconds, "total_seconds": total_seconds,
            "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
        });
        println!("{report}");
    } else {
        println!("All limits · {:.2} ms · {memory}", total_seconds * 1000.);
    }
    Ok(())
}
