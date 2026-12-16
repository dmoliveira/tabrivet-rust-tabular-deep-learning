//! Both methods return probabilities and a vector per message. Keep the
//! interactive rounds, printed medians and static charts on the same clocks.
use super::{Group, call_tables::Tables, generated, grouped, panel};
use crate::compare::text_speed::calls::pair::summaries;
use anyhow::Result;
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut times = String::from(
        "| Input | ns/message ↓ | Paired Δ ns | Change | Faster | Speed criteria met? |\n| --- | ---: | ---: | ---: | ---: | --- |\n",
    );
    let mut rates = String::from(
        "| Input | Messages/s ↑ | Range of Δ ns | Messages per process |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut memory = String::from(
        "| Input | Messages per probe | Allocations ↓ | Resizes ↓ | Frees ↓ | Vector width | Buffers per session (bytes) |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut tables = Tables::new();
    let (mut warm, mut throughput, mut tail, mut peaks) = (vec![], vec![], vec![], vec![]);
    let mut records = Vec::new();
    for row in summaries(data)? {
        let s = &row.stats;
        let title = row.title;
        let [a, b] = s.mean_ns();
        writeln!(
            times,
            "| {title} | {a:.1} → {b:.1} | {:+.1} | {:+.2}% | {}/6 | {} |",
            s.delta_ns(),
            s.change_percent(),
            s.time.faster,
            if row.recommended() { "Yes" } else { "No" }
        )?;
        let [lo, hi] = s.range_ns;
        let [x, y] = s
            .calls_per_second
            .map(|v| grouped(v.round_ties_even() as u64));
        writeln!(
            rates,
            "| {title} | {x} → {y} | {lo:+.1} to {hi:+.1} | {} |",
            grouped(s.calls as u64)
        )?;
        let [before, after] = row.heap;
        writeln!(
            memory,
            "| {title} | {} | {} → {} | {} → {} | {} → {} | {} | {} |",
            grouped(row.rows as u64),
            before.allocations,
            after.allocations,
            before.reallocations,
            after.reallocations,
            before.frees,
            after.frees,
            row.width,
            grouped(s.buffers as u64)
        )?;
        let group = |[x, y]: [f64; 2]| Group {
            title,
            bars: vec![("Separate", x), ("Together", y)],
        };
        warm.push(group([a, b]));
        throughput.push(group(s.calls_per_second.map(|rate| rate / 1e6)));
        tail.push(group(s.latency_ns.map(|q| q[2] / 1e3)));
        peaks.push(group(tables.add(title, s)?));
        let mut record = row.metrics();
        record["name"] = title.into();
        record["primary"] = row.primary.into();
        record["width"] = row.width.into();
        records.push(record);
    }
    tables.generate("text-pair", write)?;
    generated("design/text-pair-time.md", &times, write)?;
    generated("design/text-pair-rates.md", &rates, write)?;
    generated("design/text-pair-allocations.md", &memory, write)?;
    generated(
        "design/text-pair.json",
        &format!("{}\n", json!(records)),
        write,
    )?;
    let scope = "Two outputs · median of six processes";
    Ok(vec![
        (
            "text-pair-time",
            panel("Warm message (ns)", scope, false, 1, &warm)?,
        ),
        (
            "text-pair-rate",
            panel("Million messages/s", scope, true, 2, &throughput)?,
        ),
        (
            "text-pair-tail",
            panel("Message p99 (µs)", scope, false, 3, &tail)?,
        ),
        (
            "text-pair-ram",
            panel("Peak RAM (MiB)", scope, false, 3, &peaks)?,
        ),
    ])
}
