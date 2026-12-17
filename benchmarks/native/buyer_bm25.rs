//! Two catalogs, two cohorts, six retrieval rules. The cost worker never
//! constructs labels or scores the future. See buyer-bm25-protocol.md.
mod buyer_split;
#[path = "../../examples/retail/catalog.rs"]
mod catalog;
#[path = "../../examples/retail/checksum.rs"]
mod checksum;
#[path = "buyer_bm25/design.rs"]
mod design;
mod purchase_quality;
pub mod purchase_trace;

use anyhow::{Result, bail, ensure};
use buyer_split::Buyers;
use clap::{Parser, Subcommand};
use design::*;
use purchase_trace::{BUDGET, POOL};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};
use tabrivet::{
    baskets::{PurchaseHistoryBuilder, PurchaseLog},
    features::{Bm25Params, Tfidf},
    matrix::{CsrBuilder, CsrMatrix, HybridIndex},
};

#[derive(Parser)]
struct Args {
    /// Directory with the pinned catalog.csv and chronological events.csv.
    data: PathBuf,
    #[command(subcommand)]
    stage: Stage,
}

#[derive(Subcommand)]
enum Stage {
    Rehearse {
        cohort: Cohort,
    },
    Holdout {
        cohort: Cohort,
        trace: PathBuf,
    },
    Time {
        #[arg(value_parser = TIMED)]
        method: String,
    },
}

fn load(dir: &Path, end: u32) -> Result<(PurchaseLog, CsrMatrix)> {
    let names = catalog::names(dir)?;
    let text = Tfidf::fit(&names, TERMS)?.transform(&names)?;
    let mut prefix = PurchaseHistoryBuilder::new(names.len(), 302_614)?;
    let mut events = csv::Reader::from_path(dir.join("events.csv"))?;
    // Both pinned files are in day order. Stop at the first later row.
    for record in events.deserialize() {
        let (day, shopper, item) = record?;
        if day >= end {
            break;
        }
        prefix.push(day, shopper, item)?;
    }
    Ok((prefix.finish()?.with_sparse_items(text.clone())?, text))
}

fn graph(x: &CsrMatrix, method: &str) -> Result<CsrMatrix> {
    let params = Bm25Params { k1: K1, b: B };
    match method {
        "cosine" => x.presence_neighbors(LINKS, 1, BUDGET),
        "bm25" => x.bm25_neighbors(LINKS, params, BUDGET),
        "votes" => x.peer_votes(LINKS, BUDGET),
        "binary" => {
            // Only the fit is binary. Queries always use the original counts.
            let mut binary = CsrBuilder::new(x.shape().1, BUDGET)?;
            for i in 0..x.shape().0 {
                binary.push_row(x.row(i)?.iter().map(|&(id, _)| (id as usize, 1.)))?;
            }
            binary.finish()?.bm25_neighbors(LINKS, params, BUDGET)
        }
        _ => bail!("unknown graph method: {method}"),
    }
}

fn score(
    log: &PurchaseLog,
    text: &CsrMatrix,
    cohort: Cohort,
    day: u32,
    path: Option<&Path>,
) -> Result<Value> {
    let past = log.before(day)?;
    let p = Buyers::new(&past, cohort)?;
    let h = p.history.as_ref();
    let mut w = p.identity(text)?;
    let labels = p.labels(log, &past, day, &mut w)?;
    w["labels_sha256"] = json!(checksum::digest(&labels, None)?);
    w["text"] = json!(text.summary());
    let mut profiles = h.mul_sparse(text, BUDGET)?;
    profiles.normalize_rows();
    let titles = profiles.mul_sparse_top_k(&text.transpose()?, POOL, BUDGET)?;
    w["text_pool_sha256"] = json!(checksum::digest(&titles, None)?);
    let mut trace = path
        .map(|_| purchase_quality::trace::<{ METHODS.len() }>(&past, p.rows, &labels))
        .transpose()?;
    let mut record = |i: usize, pool: &CsrMatrix| {
        purchase_quality::record(
            h,
            &labels,
            pool.ranked_columns().collect(),
            Some(pool),
            trace.as_deref_mut(),
            i,
        )
    };
    for (i, &method) in METHODS[..4].iter().enumerate() {
        let g = graph(&p.reference, method)?;
        w["graphs"][method] = json!({"matrix":g.summary(),"sha256":checksum::digest(&g,None)?});
        let pool = h.mul_sparse_top_k(&g, POOL, BUDGET)?;
        w["methods"][method] = record(i, &pool)?;
        if i < TIMED.len() {
            let index = HybridIndex::new(text.clone(), g, BUDGET)?;
            let fused = index.search(h, POOL, BUDGET)?;
            let expected =
                CsrMatrix::fuse_ranks(&[(&titles, 1.), (&pool, 1.)], POOL, CONSTANT, BUDGET)?;
            ensure!(
                fused == expected,
                "{method}: different hybrid index results"
            );
            w["index_bytes"][method] = json!(index.sparse_bytes());
            w["methods"][METHODS[4 + i]] = record(4 + i, &fused)?;
        }
    }
    if let (Some(path), Some(rows)) = (path, trace) {
        purchase_quality::write(path, &rows)?;
    }
    Ok(w)
}

fn measure(log: &PurchaseLog, method: &str) -> Result<Value> {
    let past = log.before(FINAL)?;
    let h = past.history();
    let t = Instant::now();
    let g = graph(h, method)?;
    let build = t.elapsed();
    let t = Instant::now();
    let pool = h.mul_sparse_top_k(&g, POOL, BUDGET)?;
    let batch = t.elapsed();
    Ok(json!({
        "graph_seconds":build.as_secs_f64(), "batch_seconds":batch.as_secs_f64(),
        "identity":{
            "method":method, "cutoff":FINAL, "history_sha256":checksum::digest(h,None)?,
            "graph":{"matrix":g.summary(),"sha256":checksum::digest(&g,None)?},
            "candidates_sha256":checksum::digest(&pool,None)?,
        }
    }))
}

fn main() -> Result<()> {
    let Args { data, stage } = Args::parse();
    let end = match stage {
        Stage::Rehearse { .. } | Stage::Time { .. } => FINAL,
        Stage::Holdout { .. } => FINAL + HORIZON,
    };
    let (log, text) = load(&data, end)?;
    let report = match stage {
        Stage::Rehearse { cohort } => score(&log, &text, cohort, REHEARSAL, None)?,
        Stage::Holdout { cohort, trace } => score(&log, &text, cohort, FINAL, Some(&trace))?,
        Stage::Time { method } => measure(&log, &method)?,
    };
    serde_json::to_writer(std::io::stdout().lock(), &report)?;
    Ok(())
}
