//! Isolate the single-shopper histogram from batch wall time and peak RSS.
use super::{Policy, checksum, design::*, purchase_trace::*};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::time::Instant;
use tabrivet::{baskets::PurchaseLog, matrix::CsrMatrix};

fn requests(
    history: &CsrMatrix,
    affinity: Option<&CsrMatrix>,
    graph: &CsrMatrix,
    weight: f32,
    reference: &CsrMatrix,
) -> Result<Value> {
    let mut queries = Vec::new();
    for i in 0..history.shape().0 {
        queries.push((
            history.select_rows(&[i], BUDGET)?,
            affinity.map(|m| m.select_rows(&[i], BUDGET)).transpose()?,
        ));
    }
    let mut ns = Vec::with_capacity(10 * queries.len());
    for pass in 0..=10 {
        for (i, (h, a)) in queries.iter().enumerate() {
            let bonus = a.as_ref().unwrap_or(h);
            let t = Instant::now();
            let pool = h.mul_sparse_add_top_k(graph, bonus, weight, POOL, BUDGET)?;
            let elapsed = t.elapsed().as_nanos() as u64;
            ensure!(
                pool.row(0)? == reference.row(i)?,
                "different request scores"
            );
            if pass > 0 {
                ns.push(elapsed);
            }
        }
    }
    ns.sort_unstable();
    let at = |p: usize| ns[(p * ns.len()).div_ceil(100) - 1];
    Ok(json!({
        "count":ns.len(), "p50_ns":at(50), "p95_ns":at(95), "p99_ns":at(99),
    }))
}

pub(super) fn run(log: &PurchaseLog, rule: Policy, weight: f32, calls: bool) -> Result<Value> {
    ensure!(GRID.contains(&weight), "unknown weight");
    let start = Instant::now();
    let (past, affinity) = match rule {
        Policy::Count => (log.before(304)?, None),
        Policy::Decay => {
            let (past, a) = log.before_with_decay(304, HALF_LIFE, BUDGET)?;
            (past, Some(a))
        }
    };
    let h = past.history();
    let prefix_seconds = start.elapsed().as_secs_f64();
    let t = Instant::now();
    let graph = h.peer_votes(LINKS, BUDGET)?;
    let graph_seconds = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let pool =
        h.mul_sparse_add_top_k(&graph, affinity.as_ref().unwrap_or(h), weight, POOL, BUDGET)?;
    let retrieval_seconds = t.elapsed().as_secs_f64();
    let histogram = calls
        .then(|| requests(h, affinity.as_ref(), &graph, weight, &pool))
        .transpose()?;
    Ok(json!({
        "weight":weight,
        "extra_bytes":affinity.as_ref().map_or(0, |a| a.summary().sparse_bytes),
        "prefix_seconds":prefix_seconds, "graph_seconds":graph_seconds,
        "retrieval_seconds":retrieval_seconds, "requests":histogram,
        "history_sha256":checksum::digest(h,None)?,
        "graph_sha256":checksum::digest(&graph,None)?,
        "candidates_sha256":checksum::digest(&pool,None)?,
    }))
}
