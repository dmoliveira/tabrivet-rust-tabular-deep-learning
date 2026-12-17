//! Paired cost tables for shopper searches and history requests.
use super::number;
use anyhow::Result;
use serde_json::Value;
use std::fmt::Write;

pub(super) fn table(group: &str, control: &str, candidate: &str) -> String {
    format!(
        "| {group} | Measure | {control} | {candidate} | Paired Δ | {candidate} better |\n| --- | --- | ---: | ---: | ---: | ---: |\n"
    )
}

pub(super) fn append(
    table: &mut String,
    name: &str,
    m: &Value,
    index_setup: Option<&str>,
) -> Result<()> {
    let (warm, rate, rate_label, first) = if index_setup.is_some() {
        (
            "Warm ns/shopper ↓",
            "shoppers_per_second",
            "Shoppers/s ↑",
            ("First call ms ↓", 1e-6, 3),
        )
    } else {
        (
            "Warm ns/request ↓",
            "requests_per_second",
            "Requests/s ↑",
            ("First call ns ↓", 1., 1),
        )
    };
    for (key, label, scale, digits) in [
        ("warm_ns", warm, 1., 1),
        (rate, rate_label, 1., 2),
        ("p50_ns", "p50 ns ↓", 1., 1),
        ("p95_ns", "p95 ns ↓", 1., 1),
        ("p99_ns", "p99 ns ↓", 1., 1),
        ("load_us", "Load and prepare ms ↓", 0.001, 3),
        ("setup_ns", index_setup.unwrap_or_default(), 1e-6, 3),
        ("first_ns", first.0, first.1, first.2),
        ("wall_ms", "Process wall ms ↓", 1., 2),
        ("peak_mib", "Peak bytes ↓", 1_048_576., 0),
        ("peak_mib", "Peak MiB ↓", 1., 3),
    ] {
        if key == "setup_ns" && index_setup.is_none() {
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
