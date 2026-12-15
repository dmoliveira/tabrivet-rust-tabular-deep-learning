//! Compare the same API across builds; cached vectors bypass both projections.
use super::{
    Group, generated, panel,
    rank_session::{Queries, name},
};
use crate::compare::rank_session::projection::{self, Decision};
use anyhow::{Result, ensure};
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let rows = projection::summaries(data)?;
    let decision = Decision::from(&rows);
    ensure!(
        decision.adopt() && decision.improved == 18 && decision.tail_misses == 0,
        "projection results disagree with the manual"
    );
    let mut queries = Queries::new();
    let mut times = String::from(
        "| Input · API | ns/query ↓ | Paired Δ ns | Change | Faster |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut controls = times.clone();
    let (mut dense, mut csr, mut tail, mut peaks) = (vec![], vec![], vec![], vec![]);
    for row in &rows {
        let s = &row.stats;
        let name = name(row.dataset, row.format)?;
        let api = if row.api == "batch" {
            "Batch"
        } else {
            "Session"
        };
        let rss = queries.add(&name, Some(api), row.primary(), s)?;
        let [a, b] = s.mean_ns();
        let output = if row.control() {
            &mut controls
        } else {
            &mut times
        };
        writeln!(
            output,
            "| {name} · {api} | {a:.1} → {b:.1} | {:+.1} | {:+.2}% | {}/6 |",
            s.delta_ns(),
            s.change_percent(),
            s.time.faster
        )?;
        if row.api == "session" {
            let group = |[x, y]: [f64; 2]| Group {
                title: row.dataset.title(),
                bars: vec![("Before", x), ("Fixed 16", y)],
            };
            if row.format == "dense" {
                dense.push(group([a, b]));
                tail.push(group(s.latency_ns.map(|q| q[2])));
                peaks.push(group(rss));
            } else if row.format == "csr" {
                csr.push(group([a, b]));
            }
        }
    }
    queries.generate("rank-projection", write)?;
    generated("design/rank-projection-time.md", &times, write)?;
    generated("design/rank-projection-controls.md", &controls, write)?;
    let scope = "Dense · session · median of six processes";
    Ok(vec![
        (
            "rank-projection-dense",
            panel("Warm query (ns)", scope, false, 1, &dense)?,
        ),
        (
            "rank-projection-csr",
            panel(
                "Warm query (ns)",
                "CSR · session · median of six processes",
                false,
                1,
                &csr,
            )?,
        ),
        (
            "rank-projection-tail",
            panel("Query p99 (ns)", scope, false, 1, &tail)?,
        ),
        (
            "rank-projection-ram",
            panel("Peak RAM (MiB)", scope, false, 3, &peaks)?,
        ),
    ])
}
