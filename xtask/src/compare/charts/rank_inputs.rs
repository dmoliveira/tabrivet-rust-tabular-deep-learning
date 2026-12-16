//! Distinguish measured process peak RSS from the session's retained buffers.
use super::{
    Group, generated, panel,
    rank_session::{Queries, time, time_table},
};
use crate::compare::rank_session::inputs;
use anyhow::{Result, ensure};
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let rows = inputs::summaries(data)?;
    let decision = inputs::decision(&rows);
    ensure!(
        rows.len() == 12 && decision.adopt() && decision.improved == 3 && decision.tail_misses == 0,
        "ranking input results disagree with the manual"
    );
    let mut queries = Queries::new();
    let mut times = time_table();
    let mut controls = time_table();
    let mut buffers = String::from(
        "| Model | Fitted channels | Retained bytes ↓ | Bytes saved |\n| --- | ---: | ---: | ---: |\n",
    );
    let (mut warm, mut tail, mut scratch, mut peak) = (vec![], vec![], vec![], vec![]);
    for r in rows {
        let s = &r.stats;
        let key = r.design == "key";
        let design = if key { "Key" } else { "Base" };
        let name = format!("{} · {design}", r.dataset.title());
        let api = if r.format == "rows" {
            "rank"
        } else {
            "rank_sparse"
        };
        let ram = queries.add(&name, Some(api), r.primary(), s, Some(r.buffers.into()))?;
        let table = if r.control() {
            &mut controls
        } else {
            &mut times
        };
        time(table, &name, api, s)?;
        if r.format == "rows" {
            let [a, b] = r.buffers;
            writeln!(buffers, "| {name} | {} | {a} → {b} | {} |", r.width, a - b)?;
            if key {
                let group = |[a, b]: [f64; 2]| Group {
                    title: r.dataset.title(),
                    bars: vec![("Before", a), ("Direct", b)],
                };
                warm.push(group(s.mean_ns().map(|ns| ns / 1_000.)));
                tail.push(group(s.latency_ns.map(|q| q[2] / 1_000.)));
                scratch.push(group(r.buffers.map(|n| n as f64)));
                peak.push(group(ram));
            }
        }
    }
    queries.generate("rank-inputs", write)?;
    generated("design/rank-inputs-time.md", &times, write)?;
    generated("design/rank-inputs-controls.md", &controls, write)?;
    generated("design/rank-inputs-buffers.md", &buffers, write)?;
    let scope = "Key · parsed rows · median of six processes";
    Ok(vec![
        (
            "rank-inputs-time",
            panel("Warm query (µs)", scope, false, 2, &warm)?,
        ),
        (
            "rank-inputs-tail",
            panel("Query p99 (µs)", scope, false, 2, &tail)?,
        ),
        (
            "rank-inputs-buffers",
            panel(
                "Buffers (bytes)",
                "Key · one session · ten results",
                false,
                0,
                &scratch,
            )?,
        ),
        (
            "rank-inputs-ram",
            panel("Peak RAM (MiB)", scope, false, 3, &peak)?,
        ),
    ])
}
