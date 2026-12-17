//! A request is the whole ID list, not one lookup per returned row.
use super::{Group, generated, grouped, list, number, panel, shopper};
use crate::compare::{calls::Events, digest, selected_history};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, fmt::Write, path::Path};

fn count(v: &Value) -> Result<u64> {
    v.as_u64().context("missing history count")
}

// Only the two requested shoppers. Keep distinct days so the reader can
// change the cutoff without downloading or scanning the whole event log.
fn example_days(write: bool) -> Result<()> {
    let mut days = BTreeSet::new();
    let mut csv = csv::Reader::from_path("examples/retail/events.csv")?;
    for event in csv.deserialize::<(u32, u64, u32)>() {
        let (day, shopper, item) = event?;
        if matches!(shopper, 0 | 3976) {
            days.insert((day, shopper, item));
        }
    }
    ensure!(days.len() == 57, "changed example purchase days");
    generated(
        "design/selected-history-days.json",
        &format!("{}\n", json!(days)),
        write,
    )
}

fn allocation_table(report: &Value) -> Result<String> {
    let mut table = String::from(
        "| Products | Day | Request | Rows | Empty | Cells | Output bytes | Heap requests ↓ | Allocated bytes ↓ |\n| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for probes in list(&report["probes"])? {
        let output = &probes[0]["output"];
        let case = &output["case"];
        let events = [0, 1].map(|i| &probes[i]["events"]);
        let requests = |e: &Value| -> Result<u64> {
            Ok(count(&e["allocations"])? + count(&e["reallocations"])?)
        };
        writeln!(
            table,
            "| {} | {} | {} | {} | {} | {} | {} | {} → {} | {} → {} |",
            grouped(count(&output["products"])?),
            case["cutoff"],
            case["query"].as_str().context("missing query")?,
            grouped(count(&case["rows"])?),
            case["empty_rows"],
            grouped(count(&case["nonzeros"])?),
            grouped(count(&case["logical_csr_bytes"])?),
            requests(events[0])?,
            requests(events[1])?,
            grouped(count(&events[0]["allocated_bytes"])?),
            grouped(count(&events[1]["allocated_bytes"])?)
        )?;
    }
    Ok(table)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionStudy {
    protocol_sha256: String,
    anchors_sha256: String,
    products: u64,
    buffer_bytes: u64,
    probes: [SessionProbe; 6],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionProbe {
    case: Value,
    owned: Events,
    borrowed: Events,
}

// Same lists and SHA-256 answers, but a single ID per API call.
fn session_table(dir: &Path, plan: &Value, write: bool) -> Result<()> {
    const AUDITED: [&str; 2] = [
        "e98f954a096db7b30265c18af8df6e61c93c2e857b584e2986ef2ead2c641ef7",
        "38ff476ba984def9c0567c4456033cdd33d166bd7c15cc054120dbf994261f3c",
    ];
    let protocol = digest(Path::new("benchmarks/history-session-protocol.md"))?;
    let mut table = String::from(
        "| Products | Day | List | Lookups | Heap requests ↓ | Allocated bytes ↓ | Session bytes |\n| ---: | ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    for (i, expected) in AUDITED.iter().enumerate() {
        let catalog = &plan["reference"]["catalogs"][i];
        let products = count(&catalog["products"])?;
        let path = dir.join(format!("history-session-{products}.json"));
        ensure!(
            digest(&path)? == *expected,
            "changed history session record"
        );
        let study: SessionStudy = super::document(path)?;
        ensure!(
            study.protocol_sha256 == protocol
                && study.anchors_sha256 == plan["anchors_sha256"]
                && study.products == products
                && study.buffer_bytes == products * 12,
            "changed session budget, design or inputs"
        );
        for (j, probe) in study.probes.iter().enumerate() {
            let case = &catalog["cases"][j];
            let calls = count(&case["rows"])?;
            let owned = probe.owned;
            // The owned path needs product counters and two 64-bit
            // offsets for *each* lookup, plus the stored pairs.
            let minimum = calls * (4 * products + 16) + 8 * count(&case["nonzeros"])?;
            ensure!(
                probe.case == *case
                    && probe.borrowed == Events::default()
                    && owned.allocations >= calls
                    && owned.allocations == owned.frees
                    && owned.allocated_bytes >= minimum
                    && owned.allocated_bytes == owned.freed_bytes,
                "different history or allocation count"
            );
            writeln!(
                table,
                "| {} | {} | {} | {} | {} → 0 | {} → 0 | {} |",
                grouped(products),
                case["cutoff"],
                case["query"].as_str().context("missing list")?,
                grouped(calls),
                grouped(owned.allocations + owned.reallocations),
                grouped(owned.allocated_bytes),
                grouped(study.buffer_bytes)
            )?;
        }
    }
    generated("design/history-session.md", &table, write)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    example_days(write)?;
    let report = selected_history::replay(dir, false)?;
    session_table(dir, &report["plan"], write)?;
    let builds = super::event_history::figures(dir, &report["plan"], write)?;
    let mut table = shopper::table("Products · request", "Snapshot", "Direct");
    let (mut warm, mut peak, mut viewer) = (vec![], vec![], vec![]);
    let rows = list(&report["workloads"])?;
    ensure!(rows.len() == 6);
    for (i, w) in rows.iter().enumerate() {
        let title = ["Single", "Mixed", "All"][i % 3];
        let name = format!("{} · {title}", grouped(count(&w["products"])?));
        let mut m = w["measurements"].clone();
        shopper::append(&mut table, &name, &m, shopper::Call::History)?;
        let bars = |key: &str, scale: f64| -> Result<Group> {
            Ok(Group {
                title,
                bars: vec![
                    ("Snapshot", number(&m[key]["previous"])? * scale),
                    ("Direct", number(&m[key]["current"])? * scale),
                ],
            })
        };
        warm.push(bars("warm_ns", 0.001)?);
        peak.push(if m["peak_mib"].is_null() {
            Group {
                title: [
                    "Single · unavailable",
                    "Mixed · unavailable",
                    "All · unavailable",
                ][i % 3],
                bars: vec![],
            }
        } else {
            bars("peak_mib", 1.)?
        });
        m["name"] = name.into();
        m["rows"] = w["case"]["rows"].clone();
        m["empty"] = w["case"]["empty_rows"].clone();
        m["bytes"] = w["case"]["logical_csr_bytes"].clone();
        m["allocated"] = w["allocated_bytes"].clone();
        m["primary"] = w["primary"].clone();
        viewer.push(m);
    }
    generated(
        "design/selected-history-heap.md",
        &allocation_table(&report)?,
        write,
    )?;
    generated("design/selected-history-costs.md", &table, write)?;
    generated(
        "design/selected-history-costs.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let mut figures = vec![];
    for (start, subtitle, time, ram) in [
        (
            0,
            "128 products · 256 calls per process",
            "selected-history-warm-128",
            "selected-history-ram-128",
        ),
        (
            3,
            "2,877 products · 256 calls per process",
            "selected-history-warm-2877",
            "selected-history-ram-2877",
        ),
    ] {
        let range = start..start + 3;
        figures.push((
            time,
            panel(
                "Warm request (µs)",
                subtitle,
                false,
                2,
                &warm[range.clone()],
            )?,
        ));
        figures.push((
            ram,
            panel("Peak RAM (MiB)", subtitle, false, 3, &peak[range])?,
        ));
    }
    figures.extend(builds);
    Ok(figures)
}
