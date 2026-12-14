//! When does a purchase-history bonus help? Choose the weight before
//! August, then check repeats and first-time purchases separately.
#[path = "retail/checksum.rs"]
mod checksum;
mod retail;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{cmp::Ordering, path::PathBuf, time::Instant};
use tabrivet::{
    ProcessMemory,
    baskets::PurchaseLog,
    features::Tfidf,
    matrix::CsrMatrix,
    ranking::{DiscoveryReport, report_discovery_by_query},
};

const BUDGET: usize = 64 << 20;
const LINKS: usize = 20;
const POOL: usize = 50;

#[derive(Parser)]
#[command(about = "Compare peer votes, a repeat bonus and purchase history alone")]
struct Args {
    /// Directory containing catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Positive bonuses per purchase day. Plain votes (zero) always compete.
    #[arg(long, default_value = "0.1,0.25,0.5,1", value_delimiter = ',')]
    weights: Vec<f32>,
    /// Fuse each search, or keep the full product across weights.
    #[arg(long, value_enum, default_value = "fused")]
    strategy: Strategy,
    /// Also reserve every Nth validation slot for a product new to the shopper.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=50))]
    reserve_every: Option<u32>,
    /// Include all three windows, metrics, timings and digests.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, ValueEnum, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Strategy {
    Fused,
    Cached,
}

#[derive(Default, Serialize)]
struct Changes {
    up: usize,
    down: usize,
    same: usize,
    lost_all_new: usize,
}

#[derive(Serialize)]
struct Outcome {
    report: DiscoveryReport,
    vs_votes_at_50: Changes,
    ranked_sha256: String,
}

// The first call records plain votes. Each shopper has the same number
// of targets across methods, so comparing hits also compares recall.
fn evaluate(
    history: &CsrMatrix,
    labels: &CsrMatrix,
    lists: impl Iterator<Item = Vec<u32>>,
    baseline: &mut [Option<(u64, bool)>],
) -> Result<Outcome> {
    let mut hash = Sha256::new();
    let lists = lists.inspect(|ids| {
        hash.update((ids.len() as u32).to_le_bytes());
        for id in ids {
            hash.update(id.to_le_bytes());
        }
    });
    let mut changes = Changes::default();
    let report = report_discovery_by_query(history, labels, lists, &[10, POOL], |i, counts| {
        if counts.k != POOL {
            return;
        }
        let hits = counts.repeat_hits + counts.new_hits;
        let new = counts.new_hits > 0;
        let (prior, had_new) = *baseline[i].get_or_insert((hits, new));
        match hits.cmp(&prior) {
            Ordering::Greater => changes.up += 1,
            Ordering::Less => changes.down += 1,
            Ordering::Equal => changes.same += 1,
        }
        changes.lost_all_new += usize::from(had_new && !new);
    })?;
    Ok(Outcome {
        report,
        vs_votes_at_50: changes,
        ranked_sha256: hex::encode(hash.finalize()),
    })
}

impl Outcome {
    fn print(&self, name: &str, early: Option<f64>) {
        let hits = |j: usize| {
            let s = self.report.at_k[j];
            format!("{}/{}", s.repeat_hits, s.new_hits)
        };
        let ranking = &self.report.recommendations.ranking.at_k;
        println!(
            "{name:<7} {:>12} {:>6.2}% {:>10.5} {:>14} {:>13} {:>12}",
            early.map_or_else(|| "—".into(), |x| format!("{:.2}%", 100. * x)),
            100. * ranking[1].recall,
            ranking[0].ndcg,
            hits(0),
            hits(1),
            self.vs_votes_at_50.lost_all_new
        );
    }
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    args.weights.sort_unstable_by(f32::total_cmp);
    ensure!(
        (1..=63).contains(&args.weights.len())
            && args.weights.iter().all(|w| w.is_finite() && *w > 0.)
            && args.weights.windows(2).all(|w| w[0] < w[1]),
        "expected 1–63 different positive weights"
    );
    args.weights.insert(0, 0.);
    let started = Instant::now();
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let items = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(items, events)?;
    let mut windows = Vec::new();
    let mut retrieval_seconds = Vec::new();
    let mut cached_bytes = Vec::new();
    let mut means = vec![0.; args.weights.len() + 1];
    let mut best = 0;
    let mut reserved = None;
    for start in [121, 182, 243] {
        let validation = start == 243;
        if validation {
            // ANCHOR: selection
            for i in 1..args.weights.len() {
                if means[i] > means[best] {
                    best = i;
                }
            }
            // ANCHOR_END: selection
            if !args.json {
                println!(
                    "{} products · April–July chose weight {} · August–September validation",
                    names.len(),
                    args.weights[best]
                );
                println!(
                    "Weight  Early R@50 ↑  R@50 ↑  NDCG@10 ↑  Repeat/new hits@10   @50       Lost new@50 ↓"
                );
            }
        }
        let (snapshot, labels) = log.window(start..start + 61)?;
        let history = snapshot.history();
        let graph = history.peer_votes(LINKS, BUDGET)?;
        let timer = Instant::now();
        let cached = match args.strategy {
            Strategy::Fused => None,
            Strategy::Cached => Some(history.mul_sparse(&graph, BUDGET)?),
        };
        let mut seconds = timer.elapsed().as_secs_f64();
        cached_bytes.push(cached.as_ref().map_or(0, |m| m.summary().sparse_bytes));
        let mut baseline = vec![None; labels.shape().0];
        let mut rows = Vec::new();
        // History alone is a reference, never a candidate bonus.
        for (i, weight) in args
            .weights
            .iter()
            .copied()
            .map(Some)
            .chain([None])
            .enumerate()
        {
            let timer = Instant::now();
            // ANCHOR: retrieve
            let pool = match (weight, &cached) {
                (Some(w), None) => {
                    history.mul_sparse_add_top_k(&graph, history, w, POOL, BUDGET)?
                }
                (Some(w), Some(scores)) => scores.add_scaled_top_k(history, w, POOL, BUDGET)?,
                (None, _) => history.top_k(POOL, BUDGET)?,
            };
            // ANCHOR_END: retrieve
            seconds += timer.elapsed().as_secs_f64();
            let outcome = evaluate(history, &labels, pool.ranked_columns(), &mut baseline)?;
            if !validation {
                means[i] += outcome.report.recommendations.ranking.at_k[1].recall / 2.;
            } else if !args.json {
                let name = weight.map_or_else(|| "History".into(), |w| w.to_string());
                outcome.print(&name, Some(means[i]));
            }
            if args.json {
                rows.push(json!({
                    "weight": weight, "candidates_sha256": checksum::digest(&pool, None)?,
                    "outcome":outcome,
                }));
            }
            if validation
                && i == best
                && let Some(interval) = args.reserve_every
            {
                let every = interval as usize;
                // ANCHOR: slots
                let unseen = history.mul_sparse_top_k_excluding(&graph, history, POOL, BUDGET)?;
                let lists = pool.interleave_ranked(&unseen, every, POOL)?;
                // ANCHOR_END: slots
                reserved = Some(evaluate(history, &labels, lists, &mut baseline)?);
            }
        }
        retrieval_seconds.push(seconds);
        if args.json {
            windows.push(json!({
                "days":[start, start + 61], "history":history.summary(),
                "window_sha256":checksum::digest(history, Some((snapshot.shoppers(), &labels)))?,
                "graph":graph.summary(), "graph_sha256":checksum::digest(&graph, None)?,
                "rows":rows,
            }));
        }
    }
    let memory = ProcessMemory::capture();
    let total_seconds = started.elapsed().as_secs_f64();
    if args.json {
        println!(
            "{}",
            json!({
                "strategy":args.strategy, "retrieval_seconds":retrieval_seconds, "cached_bytes":cached_bytes,
                "total_seconds":total_seconds,"peak_rss_bytes":memory.peak_rss_bytes, "peak_rss_mib":memory.peak_rss_mib,
                "reserve_every":args.reserve_every,"reserved":reserved,
                "study":{"windows":windows,"links":LINKS,"pool":POOL,"early_recall":means,"chosen_weight":args.weights[best]},
            })
        );
    } else {
        if let (Some(row), Some(gap)) = (reserved, args.reserve_every) {
            row.print(&format!("1 in {gap}"), None);
            println!(
                "Reserved slots use weight {} plus unseen candidates.",
                args.weights[best]
            );
        }
        println!("Lost new: buyers who lost every first-time hit vs plain votes.");
        println!(
            "All three windows · {:.2} ms · {memory}",
            1000. * total_seconds
        );
    }
    Ok(())
}
