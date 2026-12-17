//! Compare one complete public call at a time. The two builds share the
//! same short final batch, so report actual rows/s as well as calls/s.
use super::{Group, generated, list, number, panel};
use crate::compare::paired::ensemble::speed;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const DATA: [(&str, &str); 3] = [
    ("airfoil", "Airfoil"),
    ("spam", "Spambase"),
    ("digits", "Digits"),
];

// Use the protocol's integer tests, before rounding values for display.
fn outcome(w: &Value) -> Result<String> {
    let m = &w["metrics"];
    let mut misses = Vec::new();
    if w["warm_passed"] == false {
        misses.push(if m["flags"]["warm"] == true {
            "warm regression"
        } else {
            "warm target"
        });
    }
    if m["flags"]["p99"] == true {
        misses.push("p99");
    }
    if m["peak_mib"].is_null() {
        misses.push("missing RAM");
    } else if m["flags"]["peak"] == true {
        misses.push("peak RAM");
    }
    ensure!(w["qualified"] == misses.is_empty(), "inconsistent decision");
    Ok(if misses.is_empty() {
        "met".to_owned()
    } else {
        format!("missed ({})", misses.join(", "))
    })
}

// Side medians need not be a pair. Print the median within-round
// difference alongside them rather than subtracting the two columns.
fn pair(m: &Value, key: &str, factor: f64, digits: usize) -> Result<String> {
    let v = &m[key];
    if key == "peak_mib" && v.is_null() {
        return Ok("unavailable".into());
    }
    Ok(format!(
        "{:.digits$} → {:.digits$} ({:+.digits$})",
        number(&v["previous"])? * factor,
        number(&v["current"])? * factor,
        number(&v["paired_delta"])? * factor
    ))
}

fn tables(rows: &[Value], write: bool) -> Result<()> {
    let mut viewer = Vec::with_capacity(rows.len());
    let mut decisions = String::new();
    let mut details = String::new();
    for (id, name) in DATA {
        writeln!(decisions, "**{name}**\n")?;
        decisions.push_str("| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |\n| --- | --- | ---: | ---: | ---: | ---: | --- |\n");
        let mut rates = String::new();
        let mut latency = String::new();
        let mut process = String::new();
        for w in rows.iter().filter(|w| w["dataset"] == id) {
            let m = &w["metrics"];
            let route = match w["route"].as_str() {
                Some("row") => "Direct",
                Some("rows") => "Rows",
                Some("dense") => "Dense",
                Some("csr") => "CSR",
                _ => anyhow::bail!("missing request type"),
            };
            let output = if id == "airfoil" {
                "Value".to_owned()
            } else {
                let mode = if w["scaled"] == true { "Scaled" } else { "Raw" };
                if w["k"] == 0 {
                    format!("{mode} · full")
                } else {
                    format!("{mode} · top {}", w["k"])
                }
            };
            let start = format!("| {output} | {route} · {} |", w["batch"]);
            let result = outcome(w)?;
            let p99 = m["p99_change_percent"]
                .as_f64()
                .map_or("—".into(), |v| format!("{v:+.2}%"));
            let peak = m["peak_mib"]["paired_delta"]
                .as_f64()
                .map_or("unavailable".into(), |v| format!("{v:+.3}"));
            writeln!(
                decisions,
                "{start} {}/6 | {:+.2}% | {p99} | {peak} | {result} |",
                m["warm_ns"]["wins"],
                number(&m["warm_change_percent"])?
            )?;
            let us = |key| pair(m, key, 0.001, 4);
            writeln!(
                rates,
                "{start} {} | {} | {} |",
                us("warm_ns")?,
                pair(m, "calls_per_second", 1., 1)?,
                pair(m, "rows_per_second", 1., 1)?
            )?;
            writeln!(
                latency,
                "{start} {} | {} | {} |",
                us("p50_ns")?,
                us("p95_ns")?,
                us("p99_ns")?
            )?;
            writeln!(
                process,
                "{start} {} | {} | {} | {} |",
                pair(m, "load_us", 0.001, 4)?,
                us("first_ns")?,
                pair(m, "wall_ms", 1., 3)?,
                pair(m, "peak_mib", 1., 3)?
            )?;
            let mut data = m.clone();
            for key in ["k", "scaled", "route", "batch", "rows", "passes"] {
                data[key] = w[key].clone();
            }
            data["dataset"] = name.into();
            data["result"] = result.into();
            viewer.push(data);
        }
        decisions.push('\n');
        writeln!(details, "**{name} · warm calls**\n")?;
        details.push_str("| Output | Input · batch | µs/call ↓ | Calls/s ↑ | Rows/s ↑ |\n| --- | --- | ---: | ---: | ---: |\n");
        writeln!(details, "{rates}")?;
        writeln!(details, "**{name} · individual calls**\n")?;
        details.push_str("| Output | Input · batch | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ |\n| --- | --- | ---: | ---: | ---: |\n");
        writeln!(details, "{latency}")?;
        writeln!(details, "**{name} · preparation and process costs**\n")?;
        details.push_str("| Output | Input · batch | Load and prep ms ↓ | First call µs ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n");
        writeln!(details, "{process}")?;
    }
    ensure!(viewer.len() == 55);
    decisions.pop();
    details.pop();
    generated("design/shared-speed-decisions.md", &decisions, write)?;
    generated("design/shared-speed-costs.md", &details, write)?;
    generated(
        "design/shared-speed.json",
        &format!("{}\n", json!(viewer)),
        write,
    )
}

fn group(title: &'static str, row: &Value, key: &str, factor: f64) -> Result<Group> {
    let v = &row["metrics"][key];
    Ok(Group {
        title,
        bars: vec![
            ("Before", number(&v["previous"])? * factor),
            ("Reuse", number(&v["current"])? * factor),
        ],
    })
}

// Show all six rounds of the largest warm regression. Neither the
// median nor the separately timed p99 shows how far the calls spread.
fn rounds(row: &Value, key: &str, title: &str) -> Result<String> {
    let labels = [
        "Round 1", "Round 2", "Round 3", "Round 4", "Round 5", "Round 6",
    ];
    let pairs = list(&row["metrics"][key]["pairs"])?;
    ensure!(pairs.len() == labels.len());
    let mut groups = Vec::new();
    for (title, pair) in labels.into_iter().zip(pairs) {
        groups.push(Group {
            title,
            bars: vec![
                ("Before", number(&pair[0])? / 1000.),
                ("Reuse", number(&pair[1])? / 1000.),
            ],
        });
    }
    panel(
        title,
        "Spambase · Scaled · top 1 · Rows 32",
        false,
        3,
        &groups,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = speed::verified(dir)?;
    let rows = list(&report["workloads"])?;
    tables(rows, write)?;
    let full = |id: &str, route: &str, batch: u64| {
        rows.iter()
            .find(|w| {
                w["dataset"] == id
                    && w["scaled"] == (id != "airfoil")
                    && w["route"] == route
                    && w["batch"] == batch
                    && w["k"] == 0
            })
            .context("missing full prediction")
    };
    let primary = full("spam", "dense", 1)?;
    let mut warm = Vec::new();
    for (id, name) in [
        ("row", "Direct"),
        ("rows", "Rows"),
        ("dense", "Dense"),
        ("csr", "CSR"),
    ] {
        warm.push(group(name, full("spam", id, 1)?, "warm_ns", 0.001)?);
    }
    let mut latency = Vec::new();
    for (key, title) in [("p50_ns", "p50"), ("p95_ns", "p95"), ("p99_ns", "p99")] {
        latency.push(group(title, primary, key, 0.001)?);
    }
    let mut throughput = Vec::new();
    let mut peaks = Vec::new();
    for (title, batch) in [("Dense · 1", 1), ("Dense · up to 32", 32)] {
        let w = full("spam", "dense", batch)?;
        throughput.push(group(title, w, "rows_per_second", 1.)?);
        peaks.push(group(title, w, "peak_mib", 1.)?);
    }
    let one = "Spambase · Scaled · full · one message";
    let dense = "Spambase · Scaled · full · Dense";
    let flagged = rows
        .iter()
        .find(|w| {
            w["dataset"] == "spam"
                && w["scaled"] == true
                && w["k"] == 1
                && w["route"] == "rows"
                && w["batch"] == 32
                && w["metrics"]["flags"]["warm"] == true
        })
        .context("missing flagged Spambase shortlist")?;
    Ok(vec![
        (
            "shared-speed-warm",
            panel("Warm call (µs)", one, false, 4, &warm)?,
        ),
        (
            "shared-speed-tail",
            panel(
                "Call time (µs)",
                "Spambase · Scaled · full · Dense 1",
                false,
                4,
                &latency,
            )?,
        ),
        (
            "shared-speed-rate",
            panel("Rows/s", dense, true, 1, &throughput)?,
        ),
        (
            "shared-speed-peak",
            panel("Peak RAM (MiB)", dense, false, 3, &peaks)?,
        ),
        (
            "shared-speed-rounds",
            rounds(flagged, "warm_ns", "Warm call (µs)")?,
        ),
        ("shared-speed-p99", rounds(flagged, "p99_ns", "p99 (µs)")?),
    ])
}
