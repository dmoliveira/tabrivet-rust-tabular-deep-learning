//! One record drives the printed tables, bars and per-pair deadline viewer.
use super::{Group, generated, grouped, panel};
use crate::compare::text_speed::calls::{DEADLINES_NS, summaries};
use anyhow::{Context, Result};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut warm = String::from(
        "| Input | ns/call ↓ | Δ ns | Range of Δ ns | Faster | Million calls/s ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut tail = String::from(
        "| Input | p50 ns ↓ | p95 ns ↓ | p99 ns ↓ | Δ p99 ns | Lower p99 |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut cold = String::from(
        "| Input | Load µs ↓ | Set up session ns ↓ | First call ns ↓ |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut process = String::from(
        "| Input | Wall ms ↓ | Δ ms | Peak MiB ↓ | Δ MiB | Lower peak |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut memory = String::from(
        "| Input | Messages | Allocations ↓ | Resizes ↓ | Bytes allocated ↓ | Session capacity (bytes) |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = Vec::new();
    let mut ram = Vec::new();
    let mut curves = Vec::new();
    let peak = |v: Option<f64>| v.context("missing message process peak");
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
        let [[a50, a95, a99], [b50, b95, b99]] = s.latency_ns;
        writeln!(
            tail,
            "| {title} | {a50} → {b50} | {a95} → {b95} | {a99} → {b99} | {:+.1} | {}/6 |",
            s.p99_delta_ns, s.p99_faster
        )?;
        writeln!(
            cold,
            "| {title} | {:.1} → {:.1} | {} | {} → {} |",
            s.load_us[0], s.load_us[1], s.setup_ns, s.first_ns[0], s.first_ns[1]
        )?;
        let (old, new) = (&s.time.previous, &s.time.current);
        let (r1, r2) = (peak(old.peak_mib)?, peak(new.peak_mib)?);
        writeln!(
            process,
            "| {title} | {:.2} → {:.2} | {:+.2} | {r1:.3} → {r2:.3} | {:+.3} | {}/6 |",
            old.wall_ms,
            new.wall_ms,
            s.time.paired_wall_ms,
            peak(s.time.paired_peak_mib)?,
            s.time.lower_peak.context("missing peak comparison")?
        )?;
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
    generated("design/message-latency.md", &tail, write)?;
    generated("design/message-startup.md", &cold, write)?;
    generated("design/message-process.md", &process, write)?;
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
