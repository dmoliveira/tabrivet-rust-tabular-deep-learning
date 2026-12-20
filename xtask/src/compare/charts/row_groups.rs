//! The reader comparison and the static version use the same checked costs.
use super::{Group, generated, grouped, list, number, panel, scaled_panel};
use crate::compare::class_session::groups;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn tables(report: &Value, write: bool) -> Result<()> {
    let mut viewer = vec![];
    let mut table = String::new();
    for fixture in list(&report["inputs"])? {
        let x = &fixture["input"];
        let name = fixture["name"].as_str().context("dataset")?;
        let peak = fixture["peak_rss_bytes"].as_u64().map_or_else(
            || "unavailable".to_string(),
            |v| format!("{:.2} MiB", v as f64 / 1_048_576.),
        );
        let count = |v: &Value| v.as_u64().map(grouped).context("missing count");
        writeln!(
            table,
            "**{name} · top {} ↑ {}/{} · process peak for both methods ↓ {peak}**\n",
            x["k"],
            count(&fixture["hits"])?,
            count(&x["rows"])?
        )?;
        let mut cases = vec![];
        table.push_str("| Batch | Input | Retained bytes ↓ | Allocated bytes ↓ | Requests ↓ | Halved all three? |\n| --- | --- | ---: | ---: | ---: | --- |\n");
        let mut inputs = String::from(
            "| Batch | Input | Calls | Fallbacks | Rows scored ↓ | Scorer input bytes ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
        );
        for c in list(&report["cases"])?
            .iter()
            .filter(|c| c["dataset"] == x["dataset"])
        {
            let cap = if c["batch"] == x["rows"] {
                "Whole".into()
            } else {
                count(&c["batch"])?
            };
            let route = if c["route"] == "csr" { "CSR" } else { "Dense" };
            let g = &c["grouping"];
            let costs = &c["warm"];
            // Print a single table only while both passes agree.
            ensure!(c["first"] == *costs, "show both row-group passes");
            let pair = |key: &str| -> Result<String> {
                Ok(format!(
                    "{} → {}",
                    count(&costs[key][0])?,
                    count(&costs[key][1])?
                ))
            };
            let passed = if c["qualified"] == true {
                "**Yes**"
            } else {
                "No"
            };
            writeln!(
                table,
                "| {cap} | {route} | {} | {} | {} | {passed} |",
                pair("retained_bytes")?,
                pair("allocated_bytes")?,
                pair("requests")?
            )?;
            writeln!(
                inputs,
                "| {cap} | {route} | {} | {} | {} | {} |",
                count(&c["calls"])?,
                count(&g["fallback_calls"])?,
                pair("scored")?,
                pair("input_bytes")?
            )?;
            cases.push(
                json!({"route":route,"batch":c["batch"],"calls":c["calls"],"tail":c["tail"],
                "qualified":c["qualified"],"costs":costs,"fallback":g["fallback_calls"],
                "conflicts":g["conflicts"],"affected":g["affected"],
                "changed":g["changed_if_first_label"],"copied":g["hits_if_first_label"]}),
            );
        }
        writeln!(table, "\n{inputs}")?;
        viewer.push(
            json!({"dataset":name,"rows":x["rows"],"hits":fixture["hits"],"k":x["k"],
            "peak_rss_bytes":fixture["peak_rss_bytes"],"cases":cases}),
        );
    }
    table.pop();
    generated("design/row-groups.md", &table, write)?;
    generated(
        "design/row-groups.json",
        &format!("{}\n", json!(viewer)),
        write,
    )
}

fn pair(title: &'static str, values: &Value, unit: f64) -> Result<Group> {
    Ok(Group {
        title,
        bars: vec![
            ("All rows", number(&values[0])? / unit),
            ("Grouped", number(&values[1])? / unit),
        ],
    })
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = groups::verified(dir)?;
    tables(&report, write)?;
    let rows = list(&report["cases"])?;
    let caps = |dataset: &str, route: &str, key: &str, unit: f64| -> Result<Vec<Group>> {
        rows.iter()
            .filter(|c| c["dataset"] == dataset && c["route"] == route)
            .zip(["Up to 32", "Up to 512", "Whole file"])
            .map(|(c, title)| pair(title, &c["warm"][key], unit))
            .collect()
    };
    let small = rows
        .iter()
        .filter(|c| c["batch"] == 32 && c["route"] == "csr")
        .zip(["Spambase · top 1", "Digits · top 3", "MSNBC · top 3"])
        .map(|(c, title)| pair(title, &c["warm"]["retained_bytes"], 1.))
        .collect::<Result<Vec<_>>>()?;
    let subtitle = "MSNBC · CSR · 37,053 lists delivered";
    let dense = caps("msnbc", "dense", "allocated_bytes", 1_048_576.)?;
    let csr = caps("msnbc", "csr", "allocated_bytes", 1_048_576.)?;
    let max = dense
        .iter()
        .chain(&csr)
        .flat_map(|g| &g.bars)
        .map(|b| b.1)
        .fold(0., f64::max);
    Ok(vec![
        (
            "groups-rows",
            panel(
                "Rows scored",
                subtitle,
                false,
                0,
                &caps("msnbc", "csr", "scored", 1.)?,
            )?,
        ),
        (
            "groups-requests",
            panel(
                "Heap requests",
                subtitle,
                false,
                0,
                &caps("msnbc", "csr", "requests", 1.)?,
            )?,
        ),
        (
            "groups-dense",
            scaled_panel(
                "Allocated MiB",
                "MSNBC · Dense · one pass",
                false,
                2,
                &dense,
                max,
            )?,
        ),
        (
            "groups-csr",
            scaled_panel(
                "Allocated MiB",
                "MSNBC · CSR · one pass",
                false,
                2,
                &csr,
                max,
            )?,
        ),
        (
            "groups-small",
            panel(
                "Retained bytes",
                "Largest answer · up to 32 rows · CSR",
                false,
                0,
                &small,
            )?,
        ),
        (
            "groups-control",
            panel(
                "Allocated KiB",
                "Digits · CSR · no repeated rows",
                false,
                2,
                &caps("digits", "csr", "allocated_bytes", 1024.)?,
            )?,
        ),
    ])
}
