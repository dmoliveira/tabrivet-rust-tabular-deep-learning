//! One fresh process per log. Measure construction as well as the queries
//! so moving work between them cannot masquerade as a faster workflow.
#[path = "../../examples/retail/checksum.rs"]
mod checksum;
#[path = "../../examples/retail/mod.rs"]
mod retail;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    baskets::{PurchaseLog, Snapshot},
    features::Tfidf,
    matrix::CsrMatrix,
};

#[derive(Clone, Copy, ValueEnum)]
enum Job {
    Rolling,
    Early,
    Ordered,
    Late,
    Serving,
}

#[derive(Parser)]
struct Args {
    /// Directory with the fixed catalog and purchase-day CSVs.
    directory: PathBuf,
    job: Job,
    /// Also prepare 60-day purchase affinities.
    #[arg(long)]
    decay: bool,
}

fn describe(
    day: u32,
    past: &Snapshot<'_>,
    recent: Option<&CsrMatrix>,
    labels: Option<&CsrMatrix>,
) -> Result<Value> {
    let mut gaps = Sha256::new();
    for (row, &shopper) in past.shoppers().iter().enumerate() {
        gaps.update(shopper.to_le_bytes());
        gaps.update(past.days_since_last_purchase(row)?.to_le_bytes());
    }
    let h = past.history();
    Ok(json!({
        "day":day, "gaps_sha256":hex::encode(gaps.finalize()),
        "history":h.summary(), "history_sha256":checksum::digest(h,None)?,
        "affinity":recent.map(CsrMatrix::summary),
        "decay_sha256":recent.map(|a| checksum::digest(a,None)).transpose()?,
        "labels":labels.map(CsrMatrix::summary),
        "window_sha256":labels.map(|y| checksum::digest(h,Some((past.shoppers(),y)))).transpose()?,
    }))
}

fn main() -> Result<()> {
    let Args {
        directory,
        job,
        decay,
    } = Args::parse();
    let retail::Retail { names, mut events } = retail::load(&directory)?;
    let rows = events.len();
    let days: &[u32] = match job {
        Job::Rolling => &[121, 182, 243, 304],
        Job::Early => &[121],
        Job::Ordered => {
            events.sort_unstable();
            &[121]
        }
        Job::Late => &[304],
        Job::Serving => {
            events.retain(|e| e.0 < 304);
            &[304]
        }
    };
    let mut input = Sha256::new();
    for &(day, shopper, item) in &events {
        input.update(day.to_le_bytes());
        input.update(shopper.to_le_bytes());
        input.update(u32::try_from(item)?.to_le_bytes());
    }
    let used = events.len();
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let text_sha256 = checksum::digest(&text, None)?;
    let t = Instant::now();
    let log = PurchaseLog::from_sparse(text, events)?;
    let build = t.elapsed();
    let mut windows = vec![];
    let mut times = vec![];
    for &day in days {
        let t = Instant::now();
        let (past, recent) = if decay {
            let (p, a) = log.before_with_decay(day, 60, 64 << 20)?;
            (p, Some(a))
        } else {
            (log.before(day)?, None)
        };
        let snapshot = t.elapsed();
        let (labels, label_ns) = if matches!(job, Job::Serving) {
            (None, None)
        } else {
            let t = Instant::now();
            let labels = log.labels_until(&past, day + 61)?;
            (Some(labels), Some(t.elapsed().as_nanos()))
        };
        times.push(json!({"snapshot_ns":snapshot.as_nanos(), "label_ns":label_ns}));
        windows.push(describe(day, &past, recent.as_ref(), labels.as_ref())?);
    }
    let result = json!({
        "build_ns":build.as_nanos(), "times":times,
        "identity":{
            "products":names.len(), "rows":rows, "used":used,
            "job":job.to_possible_value().unwrap().get_name(), "decay":decay,
            "input_sha256":hex::encode(input.finalize()), "text_sha256":text_sha256,
            "windows":windows,
        }
    });
    serde_json::to_writer(std::io::stdout().lock(), &result)?;
    Ok(())
}
