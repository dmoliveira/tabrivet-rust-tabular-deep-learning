//! Compare three independent RankNet passes with one pass over their union.
//! Use `cargo xtask pool-reuse <model>` to run balanced process pairs.
#[path = "retail/checksum.rs"]
mod checksum;
mod retail;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    Backend, Predictor, ProcessMemory,
    baskets::{ProductScore, PurchaseLog},
    features::Tfidf,
    matrix::{CsrBuilder, CsrMatrix},
};

const BUDGET: usize = 4 << 20;
const BATCH: usize = 128;
const SLOTS: usize = 10;

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Scenario {
    Retail,
    Repeated,
    Disjoint,
}

#[derive(Parser)]
struct Args {
    /// Best model from the bundled 128-product `cargo notebooks repeats`.
    model: PathBuf,
    /// Use the actual pools, three copies of votes, or give overlaps to the first pool.
    #[arg(long, value_enum, default_value = "retail")]
    scenario: Scenario,
    /// Score the three pools separately instead of sharing product scores.
    #[arg(long)]
    separate: bool,
}

// Preserve source order and original scores. Do not refill after removing
// overlaps: the disjoint control has exactly the retail union.
fn first_claim(pools: &[CsrMatrix; 3]) -> Result<[CsrMatrix; 3]> {
    let (rows, width) = pools[0].shape();
    let mut builders = [
        CsrBuilder::new(width, BUDGET)?,
        CsrBuilder::new(width, BUDGET)?,
        CsrBuilder::new(width, BUDGET)?,
    ];
    let mut last = vec![usize::MAX; width];
    for row in 0..rows {
        for (pool, builder) in pools.iter().zip(&mut builders) {
            builder.push_row(pool.row(row)?.iter().filter_map(|&(id, score)| {
                let id = id as usize;
                (std::mem::replace(&mut last[id], row) != row).then_some((id, score))
            }))?;
        }
    }
    let [a, b, c] = builders;
    Ok([a.finish()?, b.finish()?, c.finish()?])
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let model = Predictor::load(&args.model, Backend::Cpu)?;
    let retail::Retail { names, events } = retail::load(std::path::Path::new("examples/retail"))?;
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text, events)?;
    let (past, labels) = log.window(243..304)?;
    let history = past.history();
    let graph = history.peer_votes(20, BUDGET)?;
    let mut pools = [
        history.mul_sparse_top_k(&graph, 50, BUDGET)?,
        history.mul_sparse_add_top_k(&graph, history, 1., 50, BUDGET)?,
        history.mul_sparse_top_k_excluding(&graph, history, 50, BUDGET)?,
    ];
    match args.scenario {
        Scenario::Retail => {}
        Scenario::Repeated => pools = [pools[0].clone(), pools[0].clone(), pools[0].clone()],
        Scenario::Disjoint => pools = first_claim(&pools)?,
    }
    past.co_purchase_cosines()?;
    let shoppers = past.shoppers();
    let counts = pools.each_ref().map(|m| m.summary().nonzero);
    let mut lists: [Vec<_>; 3] = std::array::from_fn(|_| Vec::with_capacity(shoppers.len()));
    let append = |rows: &mut Vec<_>, shopper, hits: &[ProductScore]| -> Result<()> {
        ensure!(shoppers[rows.len()] == shopper, "unexpected shopper");
        rows.push(hits.to_vec());
        Ok(())
    };
    let timer = Instant::now();
    let scored = if args.separate {
        for (pool, rows) in pools.iter().zip(&mut lists) {
            past.rerank_each(&model, Some(pool), BATCH, SLOTS, |id, hits| {
                append(rows, id, hits)
            })?;
        }
        counts.iter().sum::<usize>() as u64
    } else {
        past.rerank_pools_each(&model, &pools.each_ref(), BATCH, SLOTS, |id, ranked| {
            for (rows, hits) in lists.iter_mut().zip(ranked) {
                append(rows, id, hits)?;
            }
            Ok(())
        })?
    };
    let rank_seconds = timer.elapsed().as_secs_f64();
    let mut hash = Sha256::new();
    let mut returned = 0;
    let mut empty = 0;
    let mut inputs = vec![];
    for (pool, rows) in pools.iter().zip(&lists) {
        inputs.push(checksum::digest(pool, None)?);
        ensure!(rows.len() == shoppers.len(), "missing shopper");
        for (hits, n) in rows.iter().zip(pool.row_lengths()) {
            ensure!(hits.len() == n.min(SLOTS), "incorrect output length");
            returned += hits.len();
            empty += usize::from(hits.is_empty());
            hash.update((hits.len() as u32).to_le_bytes());
            for hit in hits {
                hash.update(hit.item.to_le_bytes());
                hash.update(hit.score.to_le_bytes());
            }
        }
    }
    let report = json!({
        "scenario":args.scenario, "model_content_sha256":model.content_sha256(),
        "window_sha256":checksum::digest(history, Some((shoppers, &labels)))?,
        "batch":BATCH, "slots":SLOTS, "pool_sha256":inputs, "memberships":counts,
        "returned":returned, "empty":empty, "ranking_sha256":hex::encode(hash.finalize()),
    });
    println!(
        "{}",
        json!({
            "report":report, "network_rows":scored, "separate":args.separate,
            "rank_seconds":rank_seconds, "total_seconds":start.elapsed().as_secs_f64(),
            "peak_rss_bytes":ProcessMemory::capture().peak_rss_bytes,
        })
    );
    Ok(())
}
