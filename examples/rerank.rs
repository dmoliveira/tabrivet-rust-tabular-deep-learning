//! Score a fixed pool with the retail RankNet from `cargo notebooks candidates`.
//! `cargo xtask rerank <model>` compares this worker's three paths.
use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};
use tabrivet::{
    Backend, Predictor, ProcessMemory,
    baskets::{ProductScore, PurchaseLog, Snapshot},
    features::Tfidf,
    matrix::CsrMatrix,
    ranking::report_shortlists,
};

#[derive(Parser)]
struct Args {
    /// A retail ranking model fitted on the same catalog before this window.
    model: PathBuf,
    /// Folder containing catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Limit candidates to positive text matches. Omit to rank all products.
    #[arg(long)]
    pool: Option<usize>,
    /// Transfer features via CSV, score directly, or also keep item text sparse.
    #[arg(long, value_enum, default_value = "sparse")]
    method: Method,
}

#[derive(Clone, Copy, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Csv,
    Direct,
    Sparse,
}

const BATCH: usize = 128;
const SLOTS: usize = 10;
const BUDGET: usize = 64 << 20;

// Round-trip both files to return the same scored lists as the direct path.
fn csv_lists(
    model: &Predictor,
    snapshot: &Snapshot<'_>,
    pool: Option<&CsrMatrix>,
) -> Result<(Vec<Vec<ProductScore>>, u64)> {
    fs::create_dir_all("runs")?;
    let dir = tempfile::Builder::new()
        .prefix("scores.")
        .tempdir_in("runs")?;
    let input = dir.path().join("candidates.csv");
    let output = dir.path().join("ranked.csv");
    match pool {
        Some(mask) => snapshot.shortlist_csv(&input, mask)?,
        None => snapshot.candidates_csv(&input)?,
    }
    model.recommend_csv(&input, &output, BATCH, "query", "item", SLOTS)?;
    let mut lists = vec![Vec::new(); snapshot.shoppers().len()];
    for record in csv::Reader::from_path(&output)?.deserialize() {
        let (key, rank, item, score): (String, usize, u32, f32) = record?;
        let id = key
            .strip_prefix("0000000243-")
            .context("wrong cutoff")?
            .parse()?;
        let row = snapshot
            .shoppers()
            .binary_search(&id)
            .ok()
            .context("unknown shopper")?;
        ensure!(rank == lists[row].len() + 1 && rank <= SLOTS, "wrong rank");
        lists[row].push(ProductScore { item, score });
    }
    let bytes = fs::metadata(input)?.len() + fs::metadata(output)?.len();
    dir.close()?;
    Ok((lists, bytes))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    let model = Predictor::load(&args.model, Backend::Cpu)?;
    let mut names = Vec::new();
    for record in csv::Reader::from_path(args.data.join("catalog.csv"))?.deserialize() {
        let (item, name): (usize, String) = record?;
        ensure!(item == names.len(), "expected catalog order");
        names.push(name);
    }
    let events = csv::Reader::from_path(args.data.join("events.csv"))?
        .deserialize()
        .collect::<csv::Result<Vec<_>>>()?;
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = match args.method {
        Method::Csv | Method::Direct => PurchaseLog::new(text.to_dense(BUDGET)?, events)?,
        Method::Sparse => PurchaseLog::from_sparse(text.clone(), events)?,
    };
    let (snapshot, labels) = log.window(243..304)?;
    // Keep shared snapshot preparation outside the ranking timer, just as
    // in the original comparison when this table was built eagerly.
    if model
        .profile()
        .schema
        .features
        .iter()
        .any(|s| s == "co_purchase")
    {
        snapshot.co_purchase_cosines()?;
    }
    let pool = if let Some(k) = args.pool {
        let mut profiles = snapshot.history().mul_sparse(&text, BUDGET)?;
        profiles.normalize_rows();
        Some(profiles.mul_sparse_top_k(&text.transpose()?, k, BUDGET)?)
    } else {
        None
    };
    let (shoppers, products) = labels.shape();
    let rows = pool
        .as_ref()
        .map_or(shoppers * products, |p| p.summary().nonzero);
    let start = Instant::now();
    let (lists, csv_bytes) = match args.method {
        Method::Csv => csv_lists(&model, &snapshot, pool.as_ref())?,
        Method::Direct | Method::Sparse => {
            let mut lists = Vec::with_capacity(shoppers);
            snapshot.rerank_each(&model, pool.as_ref(), BATCH, SLOTS, |id, scores| {
                ensure!(
                    snapshot.shoppers()[lists.len()] == id,
                    "wrong shopper order"
                );
                lists.push(scores.to_vec());
                Ok(())
            })?;
            (lists, 0)
        }
    };
    let rank_seconds = start.elapsed().as_secs_f64();
    let mut digest = Sha256::new();
    for (&id, hits) in snapshot.shoppers().iter().zip(&lists) {
        digest.update(id.to_le_bytes());
        digest.update((hits.len() as u32).to_le_bytes());
        for hit in hits {
            digest.update(hit.item.to_le_bytes());
            digest.update(hit.score.to_le_bytes());
        }
    }
    let ranked = lists
        .iter()
        .map(|row| row.iter().map(|hit| hit.item).collect::<Vec<_>>());
    let validation = report_shortlists(&labels, ranked, &[SLOTS])?;
    let memory = ProcessMemory::capture();
    let report = json!({
        "method": args.method, "model_content_sha256": model.content_sha256(),
        "pool": args.pool, "batch_size": BATCH, "network_rows": rows,
        "products": products, "validation_days": [243, 304], "validation": validation,
        "ranking_sha256": hex::encode(digest.finalize()),
        "first_shopper": lists[0], "csv_bytes": csv_bytes,
        "rank_seconds": rank_seconds, "total_seconds": started.elapsed().as_secs_f64(),
        "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
