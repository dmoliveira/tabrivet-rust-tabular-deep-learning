//! One record drives the printed tables, bars and per-pair deadline viewer.
use super::{Group, call_tables::Tables, generated, grouped, panel};
use crate::compare::text_speed::calls::{DEADLINES_NS, summaries};
use anyhow::Result;
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut warm = String::from(
        "| Input | ns/call ↓ | Δ ns | Range of Δ ns | Faster | Million calls/s ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut tables = Tables::new();
    let mut memory = String::from(
        "| Input | Messages | Allocations ↓ | Resizes ↓ | Bytes allocated ↓ | Session capacity (bytes) |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = Vec::new();
    let mut ram = Vec::new();
    let mut curves = Vec::new();
    for s in summaries(data)? {
        let title = s.title;
        let [a, b] = s.mean_ns();
        let [lo, hi] = s.range_ns;
        let [x, y] = s.calls_per_second.map(|rate| rate / 1e6);
        writeln!(
            warm,
            "| {title} | {a:.1} → {b:.1} | {:+.1} | {lo:+.1} to {hi:+.1} | {}/6 | {x:.2} → {y:.2} |",
            s.delta_ns(),
            s.time.faster
        )?;
        let [r1, r2] = tables.add(title, &s)?;
        let counts = |[a, b]: [u64; 2]| format!("{} → {}", grouped(a), grouped(b));
        writeln!(
            memory,
            "| {title} | {} | {} | {} | {} | {} |",
            grouped(s.rows as u64),
            counts(s.allocations),
            counts(s.resizes),
            counts(s.allocated_bytes),
            grouped(s.buffers as u64)
        )?;
        let group = |x, y| Group {
            title,
            bars: vec![("Owned", x), ("Session", y)],
        };
        times.push(group(a, b));
        ram.push(group(r1, r2));
        curves.push(json!({"title":title, "calls":s.calls, "on_time":s.on_time}));
    }
    let deadlines = json!({"ns":DEADLINES_NS, "workloads":curves});
    generated(
        "design/message-deadlines.json",
        &format!("{deadlines}\n"),
        write,
    )?;
    generated("design/message-time.md", &warm, write)?;
    tables.generate("message", write)?;
    generated("design/message-allocations.md", &memory, write)?;
    let scope = "One message · median of six runs";
    Ok(vec![
        (
            "message-time",
            panel("Warm call (ns)", scope, false, 1, &times)?,
        ),
        (
            "message-ram",
            panel("Peak RAM (MiB)", scope, false, 2, &ram)?,
        ),
    ])
}
