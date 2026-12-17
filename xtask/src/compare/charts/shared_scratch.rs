//! One pass per route. Keep process peaks and the largest single answer
//! separate from the cumulative counters over the selection file.
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::paired::ensemble::scratch;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn pair(title: &'static str, values: &Value, divisor: f64) -> Result<Group> {
    Ok(Group {
        title,
        bars: vec![
            ("Before", number(&values[0])? / divisor),
            ("Reuse", number(&values[1])? / divisor),
        ],
    })
}

fn table(rows: &[Value], write: bool) -> Result<()> {
    let mut text = String::new();
    let mut viewer = Vec::new();
    for (id, name) in [
        ("airfoil", "Airfoil"),
        ("spam", "Spambase"),
        ("digits", "Digits"),
    ] {
        let cases: Vec<_> = rows.iter().filter(|r| r["dataset"] == id).collect();
        writeln!(text, "**{name} · {} rows**\n", cases[0]["rows"])?;
        text.push_str("| Output | Input | Batch | Calls | Bytes ↓ | Requests ↓ | Largest answer (B) ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n");
        for c in cases.iter().copied().filter(|c| c["scaled"] == false) {
            let route = match c["route"].as_str() {
                Some("row") => "Direct",
                Some("rows") => "Rows",
                Some("dense") => "Dense",
                Some("csr") => "CSR",
                _ => anyhow::bail!("missing request type"),
            };
            let output = if c["k"] == 0 {
                "Full".to_owned()
            } else {
                format!("Top {}", c["k"])
            };
            if id != "airfoil" {
                let scaled = cases
                    .iter()
                    .find(|r| {
                        r["scaled"] == true
                            && r["batch"] == c["batch"]
                            && r["k"] == c["k"]
                            && r["route"] == c["route"]
                    })
                    .context("missing scaled counterpart")?;
                ensure!(
                    ["allocated_bytes", "requests", "max_answer_bytes"]
                        .iter()
                        .all(|field| scaled[field] == c[field]),
                    "show distinct Raw and Scaled rows"
                );
            }
            let counts = |key: &str| -> Result<String> {
                let count = |i: usize| c[key][i].as_u64().map(grouped).context("missing count");
                Ok(format!("{} → {}", count(0)?, count(1)?))
            };
            writeln!(
                text,
                "| {output} | {route} | {} | {} | {} | {} | {} |",
                c["batch"],
                c["calls"],
                counts("allocated_bytes")?,
                counts("requests")?,
                counts("max_answer_bytes")?
            )?;
        }
        text.push('\n');
        for c in cases {
            viewer.push(json!({"dataset":name, "scaled":c["scaled"], "k":c["k"], "route":c["route"],
                "batch":c["batch"], "calls":c["calls"], "rows":c["rows"], "allocated_bytes":c["allocated_bytes"],
                "requests":c["requests"], "max_answer_bytes":c["max_answer_bytes"]}));
        }
    }
    text.pop();
    generated("design/shared-scratch.md", &text, write)?;
    generated(
        "design/shared-scratch.json",
        &format!("{}\n", json!(viewer)),
        write,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = scratch::verified(dir)?;
    let rows = list(&report["cases"])?;
    table(rows, write)?;
    let spam = |route: &str, batch: usize| {
        rows.iter()
            .find(|c| {
                c["dataset"] == "spam"
                    && c["scaled"] == true
                    && c["route"] == route
                    && c["batch"] == batch
                    && c["k"] == 0
            })
            .context("missing Spambase comparison")
    };
    let mut bytes = Vec::new();
    let mut requests = Vec::new();
    for (title, route, batch) in [
        ("Direct · 1", "row", 1),
        ("Dense · 1", "dense", 1),
        ("Dense · up to 32", "dense", 32),
    ] {
        let row = spam(route, batch)?;
        bytes.push(pair(title, &row["allocated_bytes"], 1.)?);
        requests.push(pair(title, &row["requests"], 1.)?);
    }
    let mut peaks = Vec::new();
    let mut retained = Vec::new();
    for (i, name) in ["Airfoil", "Spambase", "Digits"].into_iter().enumerate() {
        let input = &report["inputs"][i];
        peaks.push(pair(name, &input["peak_rss_bytes"], 1_048_576.)?);
        if i == 0 {
            continue;
        }
        let row = rows
            .iter()
            .find(|r| {
                r["dataset"] == input["input"]["dataset"]
                    && r["scaled"] == true
                    && r["route"] == "csr"
                    && r["batch"] == 32
                    && r["k"] != 0
            })
            .context("missing CSR shortlist")?;
        retained.push(pair(
            if i == 1 {
                "Spambase · top 1"
            } else {
                "Digits · top 3"
            },
            &row["max_answer_bytes"],
            1.,
        )?);
    }
    let subtitle = "Spambase · 425 messages · calibrated";
    Ok(vec![
        (
            "shared-scratch-bytes",
            panel("Allocated bytes", subtitle, false, 0, &bytes)?,
        ),
        (
            "shared-scratch-requests",
            panel("Heap requests", subtitle, false, 0, &requests)?,
        ),
        (
            "shared-scratch-output",
            panel(
                "Answer bytes",
                "Largest CSR shortlist batch · up to 32 rows",
                false,
                0,
                &retained,
            )?,
        ),
        (
            "shared-scratch-peak",
            panel(
                "Peak RAM (MiB)",
                "One process per dataset and build",
                false,
                3,
                &peaks,
            )?,
        ),
    ])
}
