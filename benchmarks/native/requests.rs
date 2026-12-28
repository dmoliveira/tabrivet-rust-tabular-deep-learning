//! Warm hybrid retrieval for incoming shoppers. The supervisor collects
//! one duration per request, and the worker verifies every returned score.
#[path = "../../examples/retail/checksum.rs"]
mod checksum;
#[path = "requests/queue.rs"]
mod queue;
#[path = "../../examples/retail/mod.rs"]
mod retail;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use serde_json::{Value, json};
use std::{io, path::PathBuf, time::Instant};
use tabrivet::{
    ProcessMemory,
    baskets::PurchaseLog,
    features::Tfidf,
    matrix::{CsrMatrix, HybridIndex},
    ranking::report_recommendations,
};

const BYTES: usize = 64 << 20;
const K: usize = 50;
const PASSES: usize = 32;

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Serial,
    Session,
    Parallel,
}

#[derive(Parser)]
struct Args {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    batch: usize,
    #[arg(long, value_enum)]
    method: Method,
    /// Offer four-shopper batches at fixed intervals independently of completions.
    #[arg(long, requires = "capacity", value_parser = clap::value_parser!(u32).range(1..=1000))]
    interval_us: Option<u32>,
    /// Waiting requests, excluding callers currently searching.
    #[arg(long, requires = "interval_us", value_parser = clap::value_parser!(u32).range(1..=4096))]
    capacity: Option<u32>,
}

#[derive(Serialize)]
struct Trial {
    report: Value,
    method: Method,
    batch: usize,
    threads: usize,
    ns: Vec<u64>,
    #[serde(flatten)]
    memory: ProcessMemory,
}

type Hit = (u32, f32);

// Independently materialize both sources. Keep the scoring and digest
// outside all request timers, with IDs tied to the original catalog order.
fn reference(history: &CsrMatrix, text: &CsrMatrix, graph: &CsrMatrix) -> Result<CsrMatrix> {
    let mut profiles = history.mul_sparse(text, BYTES)?;
    profiles.normalize_rows();
    let content = profiles.mul_sparse_top_k(&text.transpose()?, K, BYTES)?;
    let buyers = history.mul_sparse_top_k(graph, K, BYTES)?;
    CsrMatrix::fuse_ranks(&[(&content, 1.), (&buyers, 1.)], K, 60, BYTES)
}

fn measure(
    index: &HybridIndex,
    history: &CsrMatrix,
    expected: &[Vec<Hit>],
    method: Method,
    batch: usize,
) -> Result<Vec<u64>> {
    let rows = history.shape().0;
    ensure!(rows <= 1_000_000 * batch / PASSES, "too many requests");
    let calls = rows * PASSES / batch;
    let mut ns = Vec::with_capacity(calls);
    let mut session = matches!(method, Method::Session).then(|| index.session());
    let mut ids = vec![0; batch];
    let mut answers: Vec<_> = (0..batch).map(|_| Vec::with_capacity(K)).collect();
    // One untimed sweep grows reusable buffers. Restart at shopper zero
    // for measurement. Wrapping keeps every batch full without dropping
    // a tail or overrepresenting the first shoppers in the timed calls.
    for (timed, count) in [(false, rows.div_ceil(batch)), (true, calls)] {
        for request in 0..count {
            for (i, id) in ids.iter_mut().enumerate() {
                *id = (request * batch + i) % rows;
            }
            let input = history.select_rows(&ids, BYTES)?;
            let mut received = 0;
            let mut emit = |i: usize, list: &[Hit]| {
                ensure!(i == received && i < batch, "wrong response order");
                answers[i].clear();
                answers[i].extend_from_slice(list);
                received += 1;
                Ok(())
            };
            let start = Instant::now();
            match &mut session {
                Some(session) => {
                    for i in 0..batch {
                        emit(i, session.search(input.row(i)?, K)?)?;
                    }
                }
                None => index.search_each(&input, K, emit)?,
            }
            let duration = start.elapsed();
            if timed {
                ns.push(duration.as_nanos().try_into()?);
            }
            ensure!(received == batch, "missing response");
            for (&id, result) in ids.iter().zip(&answers) {
                ensure!(result == &expected[id], "wrong list for shopper row {id}");
            }
        }
    }
    Ok(ns)
}

fn main() -> Result<()> {
    let Args {
        data,
        batch,
        method,
        interval_us,
        capacity,
    } = Args::parse();
    ensure!(matches!(batch, 1 | 4 | 16), "use batches of 1, 4 or 16");
    let threads = if matches!(method, Method::Parallel) {
        ensure!(batch > 1, "one shopper always runs on the caller");
        4
    } else {
        1
    };
    let retail::Retail { names, events } = retail::load(&data)?;
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let (past, labels) = log.window(243..304)?;
    let shoppers = past.shoppers();
    let (base, incoming): (Vec<_>, Vec<_>) =
        (0..shoppers.len()).partition(|&i| shoppers[i] % 2 == 0);
    let window_sha256 = checksum::digest(past.history(), Some((shoppers, &labels)))?;
    let reference_rows = past.history().select_rows(&base, BYTES)?;
    let graph = reference_rows.presence_neighbors(10, 1, BYTES)?;
    let queries = past.history().select_rows(&incoming, BYTES)?;
    let labels = labels.select_rows(&incoming, BYTES)?;
    let query_ids = incoming.iter().map(|&i| shoppers[i]).collect::<Vec<_>>();
    let pool = reference(&queries, &text, &graph)?;
    let mut expected = Vec::with_capacity(incoming.len());
    for i in 0..incoming.len() {
        let mut hits = pool.row(i)?.to_vec();
        hits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        expected.push(hits);
    }
    let report = json!({
        "start": 243, "end": 304, "pool": K, "links": 10, "constant": 60, "passes": PASSES,
        "window_sha256": window_sha256, "reference": reference_rows.summary(),
        "graph_sha256": checksum::digest(&graph, None)?,
        "queries_sha256": checksum::digest(&queries, Some((&query_ids, &labels)))?,
        "queries": queries.summary(), "labels": labels.summary(),
        "candidates_sha256": checksum::digest(&pool, None)?, "candidates": pool.summary(),
        "quality": report_recommendations(&labels, pool.ranked_columns(), &[10, K])?,
    });
    drop(pool);
    drop(reference_rows);
    drop(past);
    drop(log);
    let index = HybridIndex::new(text, graph, BYTES)?;
    if let (Some(interval), Some(capacity)) = (interval_us, capacity) {
        ensure!(
            batch == 4 && !matches!(method, Method::Session),
            "use serial or parallel batches of four"
        );
        #[derive(Serialize)]
        struct Queued {
            report: Value,
            trace: queue::Trace,
            #[serde(flatten)]
            memory: ProcessMemory,
        }
        let trace = queue::measure(index, &queries, &expected, threads, interval, capacity)?;
        let trial = Queued {
            report,
            trace,
            memory: ProcessMemory::capture(),
        };
        serde_json::to_writer(io::stdout().lock(), &trial)?;
        return Ok(());
    }
    let index = index.with_threads(threads)?;
    let ns = measure(&index, &queries, &expected, method, batch)?;
    let trial = Trial {
        report,
        method,
        batch,
        threads,
        ns,
        memory: ProcessMemory::capture(),
    };
    serde_json::to_writer(io::stdout().lock(), &trial)?;
    Ok(())
}
