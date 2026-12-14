//! Compare materialized and row-at-a-time hybrid retrieval, reusing the
//! same graph and inverted index across four full passes over the queries.
#[path = "retail/checksum.rs"]
mod checksum;
mod retail;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    ProcessMemory,
    baskets::PurchaseLog,
    features::Tfidf,
    matrix::{CsrMatrix, HybridIndex},
    ranking::report_recommendations,
};

#[derive(Parser)]
struct Args {
    /// Catalog and events prepared before the first cutoff.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// First day of April, June or August 2011.
    #[arg(long, default_value_t = 243)]
    start: u32,
    /// Separate matrices, one row at a time, or parallel rows.
    #[arg(long, value_enum, default_value = "parallel")]
    method: Method,
    /// Number of threads for parallel search (default 4).
    #[arg(long, value_parser = clap::value_parser!(u16).range(2..=256))]
    threads: Option<u16>,
}

#[derive(Clone, Copy, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Matrices,
    Serial,
    Parallel,
}

const BYTES: usize = 64 << 20;
const POOL: usize = 50;
const LINKS: usize = 10;

enum Engine {
    Matrices {
        items: CsrMatrix,
        inverted: CsrMatrix,
        graph: CsrMatrix,
    },
    Index(HybridIndex),
}

impl Engine {
    fn search(&self, history: &CsrMatrix) -> Result<CsrMatrix> {
        match self {
            Self::Matrices {
                items,
                inverted,
                graph,
            } => {
                let text = {
                    let mut profiles = history.mul_sparse(items, BYTES)?;
                    profiles.normalize_rows();
                    profiles.mul_sparse_top_k(inverted, POOL, BYTES)?
                };
                let buyers = history.mul_sparse_top_k(graph, POOL, BYTES)?;
                CsrMatrix::fuse_ranks(&[(&text, 1.), (&buyers, 1.)], POOL, 60, BYTES)
            }
            Self::Index(index) => index.search(history, POOL, BYTES),
        }
    }

    fn sparse_bytes(&self) -> usize {
        match self {
            Self::Matrices {
                items,
                inverted,
                graph,
            } => [items, inverted, graph]
                .iter()
                .map(|m| m.summary().sparse_bytes)
                .sum(),
            Self::Index(index) => index.sparse_bytes(),
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        matches!(args.start, 121 | 182 | 243),
        "expected day 121, 182 or 243"
    );
    let threads = if matches!(args.method, Method::Parallel) {
        usize::from(args.threads.unwrap_or(4))
    } else {
        ensure!(
            args.threads.is_none(),
            "use --threads with --method parallel"
        );
        1
    };
    let total = Instant::now();
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let items = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(items.clone(), events)?;
    let (past, labels) = log.window(args.start..args.start + 61)?;
    let history = past.history();

    let start = Instant::now();
    let graph = history.presence_neighbors(LINKS, 1, BYTES)?;
    let engine = match args.method {
        Method::Matrices => Engine::Matrices {
            inverted: items.transpose()?,
            items,
            graph,
        },
        _ => Engine::Index(HybridIndex::new(items, graph, BYTES)?.with_threads(threads)?),
    };
    let build_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let first = engine.search(history)?;
    let first_seconds = start.elapsed().as_secs_f64();
    let candidates_sha256 = checksum::digest(&first, None)?;
    let candidates = first.summary();
    drop(first);

    // Release each result before the next pass. Check every score after
    // stopping its timer; evaluate only the last pass, after all timings.
    let mut reused_seconds = [0.; 3];
    let mut quality = None;
    for (i, seconds) in reused_seconds.iter_mut().enumerate() {
        let start = Instant::now();
        let pool = engine.search(history)?;
        *seconds = start.elapsed().as_secs_f64();
        ensure!(
            checksum::digest(&pool, None)? == candidates_sha256,
            "changed shortlist on repeat {}",
            i + 1
        );
        if i == 2 {
            quality = Some(report_recommendations(
                &labels,
                pool.ranked_columns(),
                &[10, POOL],
            )?);
        }
    }
    let window_sha256 = checksum::digest(history, Some((past.shoppers(), &labels)))?;
    let memory = ProcessMemory::capture();
    let report = json!({
        "method": args.method, "threads": threads, "start": args.start, "end": args.start + 61,
        "pool": POOL, "links": LINKS, "constant": 60, "index_bytes": engine.sparse_bytes(),
        "history": history.summary(), "labels": labels.summary(), "window_sha256": window_sha256,
        "candidates": candidates, "candidates_sha256": candidates_sha256, "quality": quality,
        "build_seconds": build_seconds, "first_seconds": first_seconds, "reused_seconds": reused_seconds,
        "total_seconds": total.elapsed().as_secs_f64(),
        "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
