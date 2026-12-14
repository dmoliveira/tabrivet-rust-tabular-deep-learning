//! Compare two retrieval signals and their fusion on the same 61-day window.
#[path = "retail/checksum.rs"]
mod checksum;
mod retail;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    Backend, Predictor, ProcessMemory, baskets::PurchaseLog, features::Tfidf, matrix::CsrMatrix,
    ranking::report_recommendations,
};

#[derive(Parser)]
struct Args {
    /// Catalog and events prepared before the first cutoff.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// First day of April, June or August 2011: 121, 182 or 243.
    #[arg(long, default_value_t = 243)]
    start: u32,
    /// Product descriptions, shared buyers or reciprocal rank fusion.
    #[arg(long, value_enum, default_value = "hybrid")]
    method: Method,
    /// Rank discount: each vote is 1 / (constant + one-based rank).
    #[arg(long, default_value_t = 60)]
    constant: u16,
    /// Also truncate the hybrid separately to each source's actual length per shopper.
    #[arg(long)]
    match_lengths: bool,
    /// Also score the August validation pool with a ranker for this catalog.
    #[arg(long)]
    model: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Text,
    Buyers,
    Hybrid,
}

const BYTES: usize = 64 << 20;
const POOL: usize = 50;
const LINKS: usize = 10;

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        matches!(args.start, 121 | 182 | 243),
        "expected day 121, 182 or 243"
    );
    ensure!(
        args.model.is_none() || args.start == 243,
        "the ranker uses April–July for training; evaluate on day 243"
    );
    ensure!(
        !args.match_lengths || matches!(args.method, Method::Hybrid),
        "use --match-lengths with --method hybrid"
    );
    let total = Instant::now();
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let end = args.start + 61;
    let (past, labels) = log.window(args.start..end)?;
    let history = past.history();

    // ANCHOR: retrieve
    let by_text = || -> Result<CsrMatrix> {
        let mut profiles = history.mul_sparse(&text, BYTES)?;
        profiles.normalize_rows();
        profiles.mul_sparse_top_k(&text.transpose()?, POOL, BYTES)
    };
    let by_buyers = || -> Result<CsrMatrix> {
        let graph = history.presence_neighbors(LINKS, 1, BYTES)?;
        history.mul_sparse_top_k(&graph, POOL, BYTES)
    };
    // ANCHOR_END: retrieve
    let start = Instant::now();
    let mut sources = None;
    let pool = match args.method {
        Method::Text => by_text()?,
        Method::Buyers => by_buyers()?,
        Method::Hybrid => {
            let a = by_text()?;
            let b = by_buyers()?;
            let fused = CsrMatrix::fuse_ranks(&[(&a, 1.), (&b, 1.)], POOL, args.constant, BYTES)?;
            sources = Some((a, b));
            fused
        }
    };
    let retrieve_seconds = start.elapsed().as_secs_f64();

    // Check every input score to fusion against the standalone paths.
    let mut controls = None;
    let inputs = if let Some((a, b)) = sources {
        if args.match_lengths {
            // ANCHOR: match
            let matched = |reference: &CsrMatrix| {
                let lists = pool.ranked_columns().zip(reference.row_lengths());
                let shorter = lists.map(|(mut ids, length)| {
                    ids.truncate(length);
                    ids
                });
                report_recommendations(&labels, shorter, &[10, POOL])
            };
            // ANCHOR_END: match
            controls = Some(json!({"text": matched(&a)?, "buyers": matched(&b)?}));
        }
        Some(json!({
            "text": checksum::digest(&a, None)?,
            "buyers": checksum::digest(&b, None)?,
        }))
    } else {
        None
    };
    let quality = report_recommendations(&labels, pool.ranked_columns(), &[10, POOL])?;
    let ranked = if let Some(path) = args.model {
        let model = Predictor::load(&path, Backend::Cpu)?;
        let lists = past.rerank(&model, Some(&pool), 128, 10)?;
        Some(json!({
            "model_content_sha256": model.content_sha256(),
            "quality": report_recommendations(&labels, lists, &[10])?,
        }))
    } else {
        None
    };
    let outcome = json!({
        "inputs": inputs, "candidates_sha256": checksum::digest(&pool, None)?,
        "quality": quality, "ranked": ranked,
    });
    let window_sha256 = checksum::digest(history, Some((past.shoppers(), &labels)))?;
    let memory = ProcessMemory::capture();
    let report = json!({
        "method": args.method, "start": args.start, "end": end,
        "links": LINKS, "pool": POOL, "constant": args.constant,
        "history": history.summary(), "labels": labels.summary(), "window_sha256": window_sha256,
        "outcome": outcome, "controls": controls, "retrieve_seconds": retrieve_seconds,
        "total_seconds": total.elapsed().as_secs_f64(),
        "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
