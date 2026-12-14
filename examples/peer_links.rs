//! Vary the peer links per site area while recommending up to ten unseen areas.
#[path = "retail/checksum.rs"]
mod checksum;
#[path = "msweb/visits.rs"]
mod visits;

use anyhow::{Context, Result};
use clap::Parser;
use serde_json::json;
use std::{collections::HashSet, path::PathBuf, time::Instant};
use tabrivet::{ProcessMemory, RankingReport, ranking::report_recommendations};
use visits::{BUDGET, N, Visits};

#[derive(Parser)]
struct Args {
    /// Directory containing reference.csv and validation.csv.
    #[arg(long, default_value = "examples/msweb")]
    data: PathBuf,
    /// Maximum outgoing peer links per area (1–293).
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u16).range(1..N as i64))]
    neighbors: u16,
    /// Include the hidden area's position for each validation row (0 = missed).
    #[arg(long)]
    ranks: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let mut used = HashSet::new();
    let history = Visits::load(&args.data, "reference", &mut used)?.seen;
    let visits = Visits::load(&args.data, "validation", &mut used)?;
    drop(used);
    let seen = &visits.seen;

    // ANCHOR: retrieve
    let build = Instant::now();
    let graph = history.peer_votes(usize::from(args.neighbors), BUDGET)?;
    let graph_seconds = build.elapsed().as_secs_f64();

    let search = Instant::now();
    let candidates = seen.mul_sparse_top_k_excluding(&graph, seen, 10, BUDGET)?;
    let retrieval_seconds = search.elapsed().as_secs_f64();
    // ANCHOR_END: retrieve

    // Consume one best-first list at a time. All outputs use the same tie order.
    let first = visits.keys.first().context("empty validation table")?;
    let visible: Vec<_> = seen.row(0)?.iter().map(|&(area, _)| area).collect();
    let mut ranks = Vec::new();
    let mut example = Vec::new();
    let lists = candidates.ranked_columns().enumerate().map(|(i, list)| {
        if i == 0 {
            example.clone_from(&list);
        }
        if args.ranks {
            let pos = list
                .iter()
                .position(|&area| area as usize == visits.hidden[i]);
            ranks.push(pos.map_or(0, |p| p + 1));
        }
        list
    });
    let validation =
        report_recommendations(&visits.labels()?, lists, RankingReport::DEFAULT_CUTOFFS)?;
    let mut suggestions = Vec::new();
    for area in example {
        let score = candidates.get(0, area as usize)?;
        suggestions.push(json!({"area": area, "score": score}));
    }
    let graph_sha256 = checksum::digest(&graph, None)?;
    let candidates_sha256 = checksum::digest(&candidates, None)?;
    let memory = ProcessMemory::capture();
    let mut report = json!({
        "neighbors": args.neighbors,
        "graph": graph.summary(),
        "validation": validation,
        "example": {
            "visitor": first, "visible": visible,
            "hidden": visits.hidden[0], "suggestions": suggestions,
        },
        "graph_sha256": graph_sha256, "candidates_sha256": candidates_sha256,
        "graph_seconds": graph_seconds, "retrieval_seconds": retrieval_seconds,
        "total_seconds": start.elapsed().as_secs_f64(),
        "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
    });
    if args.ranks {
        report["ranks"] = json!(ranks);
        println!("{report}");
    } else {
        println!("{report:#}");
    }
    Ok(())
}
