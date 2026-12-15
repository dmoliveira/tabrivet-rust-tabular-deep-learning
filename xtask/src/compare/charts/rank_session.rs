//! One paired replay for the shortlist guide, including the slower inputs.
use super::{Group, call_tables::Tables, generated, grouped, panel};
use crate::compare::{calls::Reading, paired::ranking::Dataset, rank_session, trials::metric};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut tables = Tables::new();
    let mut times = String::from(
        "| Input | ns/query ↓ | Paired Δ ns | Change | Faster | Speed criteria met? |\n| --- | ---: | ---: | ---: | ---: | --- |\n",
    );
    let mut rates = String::from(
        "| Input | Queries/s ↑ | Range of Δ ns | Calls per process |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut memory = String::from(
        "| Input | Queries | Allocations ↓ | Resizes ↓ | Frees ↓ | Bytes allocated ↓ | Session buffers (bytes) |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut records = vec![];
    let (mut dense, mut vectors, mut tail, mut peaks) = (vec![], vec![], vec![], vec![]);
    for row in rank_session::summaries(data)? {
        let s = &row.stats;
        let title = row.dataset.title();
        let input = match row.format {
            "dense" => "Dense",
            "rows" => "Rows",
            "csr" => "CSR",
            "embeddings" => "Vectors",
            _ => anyhow::bail!("unknown ranking input"),
        };
        let name = format!("{title} · {input}");
        let rss = tables.add(&name, s)?;
        let [a, b] = s.mean_ns();
        let [lo, hi] = s.range_ns;
        writeln!(
            times,
            "| {name} | {a:.1} → {b:.1} | {:+.1} | {:+.2}% | {}/6 | {} |",
            s.delta_ns(),
            row.change_percent(),
            s.time.faster,
            if row.recommended() { "Yes" } else { "No" }
        )?;
        let [x, y] = s
            .calls_per_second
            .map(|v| grouped(v.round_ties_even() as u64));
        writeln!(
            rates,
            "| {name} | {x} → {y} | {lo:+.1} to {hi:+.1} | {} |",
            grouped(s.calls as u64)
        )?;
        let e = row.batch;
        writeln!(
            memory,
            "| {name} | {} | {} → 0 | {} → 0 | {} → 0 | {} → 0 | {} |",
            row.queries,
            grouped(e.allocations),
            grouped(e.reallocations),
            grouped(e.frees),
            grouped(e.allocated_bytes),
            s.buffers
        )?;
        let group = |[x, y]: [f64; 2]| Group {
            title,
            bars: vec![("Batch", x), ("Session", y)],
        };
        if row.format == "dense" {
            dense.push(group([a, b]));
            tail.push(group(s.latency_ns.map(|q| q[2])));
            peaks.push(group(rss));
        } else if row.format == "embeddings" {
            vectors.push(group([a, b]));
        }
        let column = |f: fn(Reading) -> f64| metric(s.rounds.map(|pair| pair.map(f)), false);
        records.push(json!({
            "name": name, "calls": s.calls,
            "primary": row.dataset == Dataset::Retail && row.format == "dense",
            "warm_ns": metric(s.rounds.map(|pair| pair.map(|r| r.elapsed_ns as f64 / s.calls as f64)), false),
            "queries_per_second": metric(s.rounds.map(|pair| pair.map(|r| s.calls as f64 * 1e9 / r.elapsed_ns as f64)), true),
            "p50_ns": column(|r| r.latency_ns[0] as f64),
            "p95_ns": column(|r| r.latency_ns[1] as f64),
            "p99_ns": column(|r| r.latency_ns[2] as f64),
            "wall_ms": column(|r| r.wall_ms),
            "peak_mib": column(|r| r.peak_bytes.expect("all peaks checked by Tables") as f64 / 1_048_576.),
            "load_us": column(|r| r.load_ns as f64 / 1e3),
            "first_ns": column(|r| r.first_ns as f64),
        }));
    }
    ensure!(records.len() == 12 && dense.len() == 3 && vectors.len() == 3);
    tables.generate("rank-session", write)?;
    generated("design/rank-session-time.md", &times, write)?;
    generated("design/rank-session-rates.md", &rates, write)?;
    generated("design/rank-session-allocations.md", &memory, write)?;
    generated(
        "design/rank-session.json",
        &format!("{}\n", json!(records)),
        write,
    )?;
    let rows = "Dense inputs · median of six processes";
    let cached = "Cached vectors · median of six processes";
    Ok(vec![
        (
            "rank-session-dense",
            panel("Warm query (ns)", rows, false, 1, &dense)?,
        ),
        (
            "rank-session-vectors",
            panel("Warm query (ns)", cached, false, 1, &vectors)?,
        ),
        (
            "rank-session-tail",
            panel("Query p99 (ns)", rows, false, 1, &tail)?,
        ),
        (
            "rank-session-ram",
            panel("Peak RAM (MiB)", rows, false, 3, &peaks)?,
        ),
    ])
}
