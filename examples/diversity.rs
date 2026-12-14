//! One signal and execution mode for `cargo xtask diversity MODEL`.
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
    baskets::PurchaseLog,
    features::Tfidf,
    ranking::{Diversifier, report_discovery},
};

const BATCH: usize = 128;
const K: usize = 10;
const PENALTIES: [usize; 6] = [0, 2, 4, 8, 16, 32];

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Signal {
    Text,
    Buyers,
}

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Direct,
    Cached,
    Parallel,
}

#[derive(Parser)]
struct Args {
    /// RankNet best.safetensors from the bundled lesson 16 run.
    model: PathBuf,
    #[arg(long, value_enum)]
    signal: Signal,
    #[arg(long, value_enum)]
    mode: Mode,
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
    ensure!(history.shape() == (2920, 128), "unexpected retail window");
    let candidates = Diversifier::prefix_len(K, *PENALTIES.last().unwrap())?;
    let ranked = past.rerank(&model, None, BATCH, candidates)?;
    ensure!(ranked.len() == 2920 && ranked.iter().all(|r| r.len() == candidates));

    let timer = Instant::now();
    let vectors;
    let d = match args.signal {
        Signal::Text => past.content_diversifier()?,
        Signal::Buyers => {
            vectors = history.transpose()?;
            Diversifier::sparse(&vectors)?
        }
    };
    let d = match args.mode {
        Mode::Direct => d,
        Mode::Cached => d.with_pair_cache(1 << 20)?,
        Mode::Parallel => d.with_pair_cache(1 << 20)?.with_threads(4)?,
    };
    let build_seconds = timer.elapsed().as_secs_f64();
    let timer = Instant::now();
    let outputs = PENALTIES
        .into_iter()
        .map(|p| d.rerank_lists(&ranked, K, p))
        .collect::<Result<Vec<_>>>()?;
    let rerank_seconds = timer.elapsed().as_secs_f64();

    let mut rows = Vec::new();
    for (penalty, lists) in PENALTIES.into_iter().zip(outputs) {
        ensure!(lists.len() == 2920 && lists.iter().all(|r| r.len() == K));
        if penalty == 0 {
            ensure!(
                lists.iter().zip(&ranked).all(|(a, b)| a[..] == b[..K]),
                "changed RankNet prefix"
            );
        }
        let quality = report_discovery(history, &labels, &lists, &[K])?;
        let metrics = &quality.recommendations.ranking.at_k[0];
        let overlap = d.report_overlap(&lists, K)?;
        ensure!(
            overlap.pairs == 131400
                && overlap.missing_pairs == 0
                && overlap.mean_positive_cosine.is_some()
        );
        let mut hash = Sha256::new();
        for id in lists.iter().flatten() {
            hash.update(id.to_le_bytes());
        }
        rows.push(json!({
            "penalty":penalty, "ranking_sha256":hex::encode(hash.finalize()),
            "ndcg":metrics.ndcg, "recall":metrics.recall,
            "distinct":quality.recommendations.exposure[0].distinct_items,
            "repeat_hits":quality.at_k[0].repeat_hits, "first_time_hits":quality.at_k[0].new_hits,
            "pairs":overlap.pairs, "missing_pairs":overlap.missing_pairs,
            "mean_positive_cosine":overlap.mean_positive_cosine,
        }));
    }
    let report = json!({
        "signal":args.signal, "model_content_sha256":model.content_sha256(),
        "window_sha256":checksum::digest(history, Some((past.shoppers(), &labels)))?,
        "shoppers":ranked.len(), "batch":BATCH, "candidates":candidates, "slots":K, "rows":rows,
    });
    println!(
        "{}",
        json!({
            "report":report, "mode":args.mode, "storage_bytes":d.storage_bytes(),
            "build_seconds":build_seconds, "rerank_seconds":rerank_seconds,
            "total_seconds":start.elapsed().as_secs_f64(),
            "peak_rss_bytes":ProcessMemory::capture().peak_rss_bytes,
        })
    );
    Ok(())
}
