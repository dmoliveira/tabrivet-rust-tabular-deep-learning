//! Retrieve products by shared buyers. Optional RankNet model for the same catalog.
mod retail;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    Backend, Predictor, ProcessMemory, baskets::PurchaseLog, features::Tfidf, matrix::CsrMatrix,
    ranking::report_shortlists,
};

const BUDGET: usize = 64 << 20;
const POOL: usize = 50;

#[derive(Parser)]
struct Args {
    /// Prepared retail directory containing catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Maximum outgoing neighbors per product. The shopper pool stays at 50.
    #[arg(long, default_value_t = 10)]
    neighbors: usize,
    /// Minimum distinct buyers for each pair. Dense reference uses one.
    #[arg(long, default_value_t = 1)]
    min_shared: usize,
    /// Compute the graph directly in CSR or first form a dense square table.
    #[arg(long, value_enum, default_value = "sparse")]
    method: Method,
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
}

fn digest(matrix: &CsrMatrix) -> Result<String> {
    let mut hash = Sha256::new();
    for i in 0..matrix.shape().0 {
        let row = matrix.row(i)?;
        hash.update((row.len() as u32).to_le_bytes());
        for &(item, score) in row {
            hash.update(item.to_le_bytes());
            hash.update(score.to_le_bytes());
        }
    }
    Ok(hex::encode(hash.finalize()))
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
    let start = Instant::now();
    let retail::Retail { names, events } = retail::load(&args.data)?;
    ensure!(args.item < names.len(), "unknown item ID");
    // Only the optional ranker uses text; both paths prepare the same snapshot.
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text, events)?;
    let (snapshot, labels) = log.window(243..304)?;
    let history = snapshot.history();
    let graph_start = Instant::now();
    let graph = match args.method {
        Method::Dense => snapshot
            .co_purchase_cosines()?
            .to_sparse_neighbors(args.neighbors, BUDGET)?,
        Method::Sparse => history.presence_neighbors(args.neighbors, args.min_shared, BUDGET)?,
    };
    let graph_seconds = graph_start.elapsed().as_secs_f64();
    let candidates = history.mul_sparse_top_k(&graph, POOL, BUDGET)?;
    let validation = report_shortlists(&labels, candidates.ranked_columns(), &[10, POOL])?;
    let ranking = if let Some(path) = &args.model {
        let model = Predictor::load(path, Backend::Cpu)?;
        let lists = snapshot.rerank(&model, Some(&candidates), 128, 10)?;
        Some(json!({
            "model_content_sha256": model.content_sha256(),
            "validation": report_shortlists(&labels, lists, &[10])?,
        }))
    } else {
        None
    };
    let mut nearest = graph.row(args.item)?.to_vec();
    nearest.sort_by(|a, b| b.1.total_cmp(&a.1));
    let closest: Vec<_> = nearest
        .into_iter()
        .take(3)
        .map(|(id, score)| json!({"item": id, "name": names[id as usize], "cosine": score}))
        .collect();
    let graph_sha256 = digest(&graph)?;
    let candidates_sha256 = digest(&candidates)?;
    let memory = ProcessMemory::capture();
    let report = json!({
        "method": args.method, "neighbors": args.neighbors, "min_shared": args.min_shared,
        "pool": POOL, "validation_days": [243, 304],
        "history": history.summary(), "graph": graph.summary(), "candidates": candidates.summary(),
        "graph_sha256": graph_sha256, "candidates_sha256": candidates_sha256,
        "example": {"item": args.item, "name": names[args.item], "closest": closest},
        "validation": validation, "ranking": ranking,
        "graph_seconds": graph_seconds, "total_seconds": start.elapsed().as_secs_f64(),
        "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
