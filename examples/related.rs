//! Retrieve products by shared buyers. Optional RankNet model for the same catalog.
#[path = "retail/checksum.rs"]
mod checksum;
#[path = "retail/counts.rs"]
mod counts;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    Backend, Predictor, ProcessMemory,
    features::{Bm25Params, Tfidf},
    ranking::{report_recommendations, report_shortlists},
};

const BUDGET: usize = 64 << 20;
const POOL: usize = 50;

#[derive(Parser)]
struct Args {
    /// Prepared retail directory containing catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Limit raw CSV records, including duplicates (default: u32::MAX).
    #[arg(long, value_name = "ROWS")]
    max_events: Option<u32>,
    /// Maximum outgoing neighbors per product. The shopper pool stays at 50.
    #[arg(long, default_value_t = 10)]
    neighbors: usize,
    /// Minimum distinct buyers for cosine pairs with --method sparse.
    #[arg(long, default_value_t = 1)]
    min_shared: usize,
    /// Cosine via CSR or dense, peer votes, or BM25 on purchase-day counts.
    #[arg(long, value_enum, default_value = "sparse")]
    method: Method,
    /// BM25 count saturation (default 1.2). Zero treats counts as presence.
    #[arg(long)]
    k1: Option<f64>,
    /// BM25 length normalization from 0 to 1 (default 0.75).
    #[arg(long)]
    b: Option<f64>,
    /// Show the three closest neighbors of this product ID.
    #[arg(long, default_value_t = 0)]
    item: usize,
    /// Also rerank for ten slots with a retail model trained on this catalog.
    #[arg(long)]
    model: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Dense,
    Sparse,
    Votes,
    Bm25,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (1..=65_536).contains(&args.neighbors),
        "neighbors must be 1..65536"
    );
    ensure!(args.min_shared > 0, "min_shared must be positive");
    ensure!(
        matches!(args.method, Method::Sparse) || args.min_shared == 1,
        "use --method sparse to change min-shared"
    );
    ensure!(
        matches!(args.method, Method::Bm25) || (args.k1.is_none() && args.b.is_none()),
        "use --method bm25 with --k1 or --b"
    );
    let defaults = Bm25Params::default();
    let params = Bm25Params {
        k1: args.k1.unwrap_or(defaults.k1),
        b: args.b.unwrap_or(defaults.b),
    };
    let start = Instant::now();
    let names = counts::names(&args.data)?;
    ensure!(args.item < names.len(), "unknown item ID");
    let sales = counts::load(&args.data, names.len(), args.max_events)?;
    // Only the optional ranker needs product vectors, ages and popularity.
    let (log, snapshot, window);
    let (history, labels, ranker) = if let Some(path) = &args.model {
        let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
        log = sales.with_sparse_items(text)?;
        let labels;
        (snapshot, labels) = log.window(243..304)?;
        (snapshot.history(), labels, Some((&snapshot, path)))
    } else {
        window = sales.window(243..304, BUDGET)?;
        drop(sales);
        (&window.history, window.labels, None)
    };
    let graph_start = Instant::now();
    let graph = match args.method {
        Method::Dense => match ranker {
            Some((past, _)) => past
                .co_purchase_cosines()?
                .to_sparse_neighbors(args.neighbors, BUDGET)?,
            None => history
                .presence_cosines(BUDGET)?
                .to_sparse_neighbors(args.neighbors, BUDGET)?,
        },
        Method::Sparse => history.presence_neighbors(args.neighbors, args.min_shared, BUDGET)?,
        Method::Votes => history.peer_votes(args.neighbors, BUDGET)?,
        Method::Bm25 => history.bm25_neighbors(args.neighbors, params, BUDGET)?,
    };
    let graph_seconds = graph_start.elapsed().as_secs_f64();
    let candidates = history.mul_sparse_top_k(&graph, POOL, BUDGET)?;
    let validation = report_recommendations(&labels, candidates.ranked_columns(), &[10, POOL])?;
    let ranking = if let Some((past, path)) = ranker {
        let model = Predictor::load(path, Backend::Cpu)?;
        let lists = past.rerank(&model, Some(&candidates), 128, 10)?;
        Some(json!({
            "model_content_sha256": model.content_sha256(),
            "validation": report_shortlists(&labels, lists, &[10])?,
        }))
    } else {
        None
    };
    let mut nearest = graph.row(args.item)?.to_vec();
    nearest.sort_by(|a, b| b.1.total_cmp(&a.1));
    let metric = match args.method {
        Method::Votes => "vote",
        Method::Bm25 => "bm25",
        Method::Dense | Method::Sparse => "cosine",
    };
    let closest: Vec<_> = nearest
        .into_iter()
        .take(3)
        .map(|(id, score)| json!({"item": id, "name": names[id as usize], (metric): score}))
        .collect();
    let graph_sha256 = checksum::digest(&graph, None)?;
    let candidates_sha256 = checksum::digest(&candidates, None)?;
    let memory = ProcessMemory::capture();
    let mut report = json!({
        "method": args.method, "neighbors": args.neighbors, "min_shared": args.min_shared,
        "pool": POOL, "validation_days": [243, 304],
        "history": history.summary(), "graph": graph.summary(), "candidates": candidates.summary(),
        "graph_sha256": graph_sha256, "candidates_sha256": candidates_sha256,
        "example": {"item": args.item, "name": names[args.item], "closest": closest},
        "validation": validation.ranking, "exposure": validation.exposure, "ranking": ranking,
        "graph_seconds": graph_seconds, "total_seconds": start.elapsed().as_secs_f64(),
        "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
    });
    if matches!(args.method, Method::Bm25) {
        report["bm25"] = json!(params);
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
