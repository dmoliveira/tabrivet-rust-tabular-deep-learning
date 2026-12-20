//! Compare complete public calls. Both sides keep the short final batch,
//! so report actual rows/s as well as calls/s.
mod classes;
mod residual;
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::paired::ensemble::speed;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

#[derive(Clone, Copy, PartialEq)]
enum Study {
    Shared,
    Classes,
    Residual,
}

impl Study {
    fn labels(self) -> [&'static str; 2] {
        match self {
            Study::Shared => ["Before", "Reuse"],
            Study::Classes => ["Owned", "Session"],
            Study::Residual => ["Generic", "Fixed"],
        }
    }

    fn group(self, title: &'static str, row: &Value, key: &str, factor: f64) -> Result<Group> {
        let v = &row["metrics"][key];
        let [a, b] = self.labels();
        Ok(Group {
            title,
            bars: vec![
                (a, number(&v["previous"])? * factor),
                (b, number(&v["current"])? * factor),
            ],
        })
    }

    fn output(self, w: &Value) -> Result<String> {
        if w["dataset"] == "airfoil" {
            return Ok("Value".into());
        }
        let mode = match self {
            Study::Shared | Study::Residual if w["scaled"] == true => "Scaled",
            Study::Shared | Study::Residual => "Raw",
            Study::Classes => super::class_session::model(w)?,
        };
        Ok(if w["k"] == 0 {
            format!("{mode} · full")
        } else {
            format!("{mode} · top {}", w["k"])
        })
    }
}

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

fn tables(rows: &[Value], study: Study, write: bool) -> Result<()> {
    let (stem, datasets, count) = match study {
        Study::Shared | Study::Residual => (
            if study == Study::Shared {
                "shared-speed"
            } else {
                "residual-speed"
            },
            [
                ("airfoil", "Airfoil"),
                ("spam", "Spambase"),
                ("digits", "Digits"),
            ],
            if study == Study::Shared { 55 } else { 26 },
        ),
        Study::Classes => (
            "class-speed",
            [
                ("msnbc", "MSNBC"),
                ("spam", "Spambase"),
                ("digits", "Digits"),
            ],
            80,
        ),
    };
    let mut viewer = Vec::with_capacity(rows.len());
    let mut decisions = String::new();
    let mut details = String::new();
    for (id, name) in datasets {
        writeln!(decisions, "**{name}**\n")?;
        decisions.push_str("| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |\n| --- | --- | ---: | ---: | ---: | ---: | --- |\n");
        let mut rates = String::new();
        let mut latency = String::new();
        let mut process = String::new();
        let mut setup = String::new();
        for w in rows.iter().filter(|w| w["dataset"] == id) {
            let m = &w["metrics"];
            let route = super::class_session::route(w)?;
            let output = study.output(w)?;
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
            for key in ["k", "route", "batch", "rows", "passes"] {
                data[key] = w[key].clone();
            }
            match study {
                Study::Shared => data["scaled"] = w["scaled"].clone(),
                Study::Residual => {
                    for key in [
                        "scaled",
                        "primary",
                        "calls_per_pass",
                        "allocated_bytes",
                        "requests",
                    ] {
                        data[key] = w[key].clone();
                    }
                }
                Study::Classes => {
                    let count = |key: &str| w[key].as_u64().map(grouped).context("missing count");
                    writeln!(
                        setup,
                        "{start} {} | {} | {:.4} | {} |",
                        count("rows")?,
                        count("calls_per_pass")?,
                        number(&m["session_setup_ns"]["median"])? / 1000.,
                        count("buffer_bytes")?
                    )?;
                    data["mode"] = super::class_session::model(w)?.into();
                    data["buffer_bytes"] = w["buffer_bytes"].clone();
                    data["calls_per_pass"] = w["calls_per_pass"].clone();
                }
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
        if !setup.is_empty() {
            writeln!(details, "**{name} · one Session per process**\n")?;
            details.push_str("| Output | Input · batch | Rows/pass | Calls/pass | Setup µs ↓ | Buffer bytes ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n");
            writeln!(details, "{setup}")?;
        }
    }
    ensure!(viewer.len() == count && rows.len() == count);
    decisions.pop();
    details.pop();
    generated(&format!("design/{stem}-decisions.md"), &decisions, write)?;
    generated(&format!("design/{stem}-costs.md"), &details, write)?;
    generated(
        &format!("design/{stem}.json"),
        &format!("{}\n", json!(viewer)),
        write,
    )
}

// Neither the median nor the separately timed p99 shows the spread
// between processes. Keep the original round order on both clocks.
fn rounds(study: Study, row: &Value, key: &str, title: &str, subtitle: &str) -> Result<String> {
    let labels = [
        "Round 1", "Round 2", "Round 3", "Round 4", "Round 5", "Round 6",
    ];
    let pairs = list(&row["metrics"][key]["pairs"])?;
    ensure!(pairs.len() == labels.len());
    let [a, b] = study.labels();
    let mut groups = Vec::new();
    for (title, pair) in labels.into_iter().zip(pairs) {
        groups.push(Group {
            title,
            bars: vec![
                (a, number(&pair[0])? / 1000.),
                (b, number(&pair[1])? / 1000.),
            ],
        });
    }
    panel(title, subtitle, false, 3, &groups)
}

fn shared(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = speed::verified(dir)?;
    let rows = list(&report["workloads"])?;
    tables(rows, Study::Shared, write)?;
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
        warm.push(Study::Shared.group(name, full("spam", id, 1)?, "warm_ns", 0.001)?);
    }
    let mut latency = Vec::new();
    for (key, title) in [("p50_ns", "p50"), ("p95_ns", "p95"), ("p99_ns", "p99")] {
        latency.push(Study::Shared.group(title, primary, key, 0.001)?);
    }
    let mut throughput = Vec::new();
    let mut peaks = Vec::new();
    for (title, batch) in [("Dense · 1", 1), ("Dense · up to 32", 32)] {
        let w = full("spam", "dense", batch)?;
        throughput.push(Study::Shared.group(title, w, "rows_per_second", 1.)?);
        peaks.push(Study::Shared.group(title, w, "peak_mib", 1.)?);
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
    let flagged_rounds = |key, title| {
        rounds(
            Study::Shared,
            flagged,
            key,
            title,
            "Spambase · Scaled · top 1 · Rows 32",
        )
    };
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
            flagged_rounds("warm_ns", "Warm call (µs)")?,
        ),
        ("shared-speed-p99", flagged_rounds("p99_ns", "p99 (µs)")?),
    ])
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut graphs = shared(dir, write)?;
    graphs.extend(classes::figures(dir, write)?);
    graphs.extend(residual::figures(dir, write)?);
    Ok(graphs)
}
