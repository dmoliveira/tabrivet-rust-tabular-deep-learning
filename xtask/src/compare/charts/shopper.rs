//! Paired cost tables for shopper searches, history requests and reports.
use super::{Group, grouped, number, panel};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::fmt::Write;

pub(super) fn table(group: &str, control: &str, candidate: &str) -> String {
    format!(
        "| {group} | Measure | {control} | {candidate} | Paired Δ | {candidate} better |\n| --- | --- | ---: | ---: | ---: | ---: |\n"
    )
}

#[derive(Clone, Copy)]
pub(super) enum Call {
    History,
    Report,
    Index(&'static str),
    Micros(&'static str),
}

pub(super) fn append(table: &mut String, name: &str, m: &Value, call: Call) -> Result<()> {
    let (warm, rate, rate_label) = match call {
        Call::History => ("Warm ns/request ↓", "requests_per_second", "Requests/s ↑"),
        Call::Report => ("Warm ms/report ↓", "reports_per_second", "Reports/s ↑"),
        _ => ("Warm ns/shopper ↓", "shoppers_per_second", "Shoppers/s ↑"),
    };
    let (scale, digits, p50, p95, p99) = match call {
        Call::Report => (1e-6, 3, "p50 ms ↓", "p95 ms ↓", "p99 ms ↓"),
        _ => (1., 1, "p50 ns ↓", "p95 ns ↓", "p99 ns ↓"),
    };
    let (setup, first) = match call {
        Call::History => (("", 1., 0), ("First call ns ↓", 1., 1)),
        Call::Report => (("", 1., 0), ("First report ms ↓", 1e-6, 3)),
        Call::Index(label) => ((label, 1e-6, 3), ("First call ms ↓", 1e-6, 3)),
        // Retain half a nanosecond for the shorter setup and first calls.
        Call::Micros(label) => ((label, 0.001, 4), ("First call µs ↓", 0.001, 4)),
    };
    for (key, label, scale, digits) in [
        ("warm_ns", warm, scale, digits),
        (rate, rate_label, 1., 2),
        ("p50_ns", p50, scale, digits),
        ("p95_ns", p95, scale, digits),
        ("p99_ns", p99, scale, digits),
        ("load_us", "Load and prepare ms ↓", 0.001, 3),
        ("setup_ns", setup.0, setup.1, setup.2),
        ("first_ns", first.0, first.1, first.2),
        ("wall_ms", "Process wall ms ↓", 1., 2),
        ("peak_mib", "Peak bytes ↓", 1_048_576., 0),
        ("peak_mib", "Peak MiB ↓", 1., 3),
    ] {
        if label.is_empty() {
            continue;
        }
        let v = &m[key];
        if key == "peak_mib" && v.is_null() {
            writeln!(
                table,
                "| {name} | {label} | unavailable | unavailable | — | — |"
            )?;
            continue;
        }
        writeln!(
            table,
            "| {name} | {label} | {:.digits$} | {:.digits$} | {:+.digits$} | {}/6 |",
            number(&v["previous"])? * scale,
            number(&v["current"])? * scale,
            number(&v["paired_delta"])? * scale,
            v["wins"]
        )?;
    }
    Ok(())
}

pub(super) const CATALOGS: [&str; 4] = [
    "128 · Float32",
    "128 · Int8",
    "2,877 · Float32",
    "2,877 · Int8",
];

pub(super) fn change([a, b]: [u64; 2]) -> String {
    format!("{} → {}", grouped(a), grouped(b))
}

pub(super) fn bars(title: &'static str, [a, b]: [&'static str; 2], [x, y]: [f64; 2]) -> Group {
    Group {
        title,
        bars: vec![(a, x), (b, y)],
    }
}

/// Precomputed and live searches use the same clock schedule. Scale
/// warm and tail times separately per catalog so small bars stay legible.
pub(super) fn clocks(
    rows: &[Value],
    sides: [&'static str; 2],
    peak_id: &'static str,
    [small, full]: [[&'static str; 2]; 2],
    digits: usize,
) -> Result<Vec<(&'static str, String)>> {
    ensure!(rows.len() == CATALOGS.len());
    let (mut warm, mut tail, mut peak) = (vec![], vec![], vec![]);
    for (i, (title, m)) in CATALOGS.into_iter().zip(rows).enumerate() {
        ensure!(m["name"] == title);
        for (key, scale, groups) in [
            ("warm_ns", 0.001, &mut warm),
            ("p99_ns", 0.001, &mut tail),
            ("peak_mib", 1., &mut peak),
        ] {
            let v = &m[key];
            if key == "peak_mib" && v.is_null() {
                groups.push(Group {
                    title: [
                        "128 · Float32 · unavailable",
                        "128 · Int8 · unavailable",
                        "2,877 · Float32 · unavailable",
                        "2,877 · Int8 · unavailable",
                    ][i],
                    bars: vec![],
                });
            } else {
                groups.push(bars(
                    title,
                    sides,
                    [
                        number(&v["previous"])? * scale,
                        number(&v["current"])? * scale,
                    ],
                ));
            }
        }
    }
    let mut figures = vec![(
        peak_id,
        panel(
            "Peak RAM (MiB)",
            "Throughput processes · through exit",
            false,
            3,
            &peak,
        )?,
    )];
    for (offset, subtitle, [warm_id, tail_id]) in [
        (0, "128 products · 4 passes × 3,351 shoppers", small),
        (2, "2,877 products · 1 pass × 3,602 shoppers", full),
    ] {
        let range = offset..offset + 2;
        figures.push((
            warm_id,
            panel(
                "Warm call (µs)",
                subtitle,
                false,
                digits,
                &warm[range.clone()],
            )?,
        ));
        figures.push((
            tail_id,
            panel("Shopper p99 (µs)", subtitle, false, digits, &tail[range])?,
        ));
    }
    Ok(figures)
}
