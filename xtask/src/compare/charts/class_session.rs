//! A session changes ownership, not answers. Show the effect of switching
//! models on exactly the same readers separately from the allocator study.
use super::{Group, generated, grouped, list, number, panel, scaled_panel};
use crate::compare::{
    class_session,
    suffix::shortlists::{GROUPS, MODELS, Report},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn readers(report: &Report, write: bool) -> Result<[String; 2]> {
    let mut table = String::from(
        "| Readers | Model | Top 1 ↑ | Top 3 ↑ | Log loss ↓ | Brier ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut changes = String::from(
        "| Readers | Model | Fixed at 1 ↑ | Lost at 1 ↓ | Fixed at 3 ↑ | Lost at 3 ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    for (g, group) in GROUPS.into_iter().enumerate() {
        let base = report.scores[0].groups[g];
        for (label, result) in MODELS.into_iter().zip(&report.scores) {
            let m = result.groups[g];
            ensure!(base.rows == m.rows);
            let [one, three] = m.hits.map(|n| grouped(n as u64));
            let n = grouped(m.rows as u64);
            writeln!(
                table,
                "| {group} · {n} | {label} | {one} | {three} | {:.6} | {:.6} |",
                m.log_loss, m.brier
            )?;
            if label != "Solo" {
                for k in 0..2 {
                    ensure!(m.hits[k] + m.hurt[k] == base.hits[k] + m.helped[k]);
                }
                writeln!(
                    changes,
                    "| {group} | {label} | {} | {} | {} | {} |",
                    m.helped[0], m.hurt[0], m.helped[1], m.hurt[1]
                )?;
            }
        }
    }
    generated("design/section-quality.md", &table, write)?;
    generated("design/section-pairs.md", &changes, write)?;
    let mut examples = String::from(
        "| Visitor | Next | Solo | Mean | XGBoost |\n| ---: | --- | --- | --- | --- |\n",
    );
    for case in &report.examples {
        let names = |i: usize| case.top[i].map(|j| report.names[j].as_str()).join(", ");
        writeln!(
            examples,
            "| {} | {} | {} | {} | {} |",
            grouped(case.row as u64),
            report.names[case.actual],
            names(0),
            names(3),
            names(4)
        )?;
    }
    generated("design/section-examples.md", &examples, write)?;
    let view = json!({"names":report.names,"examples":report.examples});
    generated("design/section-lists.json", &format!("{view}\n"), write)?;

    let mut fixed = Vec::new();
    let mut lost = Vec::new();
    let mut maximum = 0_f64;
    for (title, model, k) in [
        ("Mean · top 1", 1, 0),
        ("Mean · top 3", 1, 1),
        ("XGBoost · top 1", 2, 0),
        ("XGBoost · top 3", 2, 1),
    ] {
        let mut gained = Group {
            title,
            bars: vec![],
        };
        let mut missed = Group {
            title,
            bars: vec![],
        };
        for (g, label) in [(1, "Stay"), (2, "Switch")] {
            let m = report.scores[model].groups[g];
            maximum = maximum.max(m.helped[k].max(m.hurt[k]) as f64);
            gained.bars.push((label, m.helped[k] as f64));
            missed.bars.push((label, m.hurt[k] as f64));
        }
        fixed.push(gained);
        lost.push(missed);
    }
    let subtitle = "MSNBC validation · compared with Solo";
    Ok([
        scaled_panel("New hits", subtitle, true, 0, &fixed, maximum)?,
        scaled_panel("Lost hits", subtitle, false, 0, &lost, maximum)?,
    ])
}

pub(super) fn model(input: &Value) -> Result<&'static str> {
    Ok(match input["mode"].as_str() {
        Some("solo") => "Solo",
        Some("mean") => "Mean",
        Some("scaled") => "Scaled",
        _ => anyhow::bail!("unknown classifier"),
    })
}

pub(super) fn route(input: &Value) -> Result<&'static str> {
    Ok(match input["route"].as_str() {
        Some("row") => "Direct",
        Some("rows") => "Rows",
        Some("dense") => "Dense",
        Some("csr") => "CSR",
        _ => anyhow::bail!("unknown input"),
    })
}

fn heap(rows: &[Value], inputs: &[Value], write: bool) -> Result<[String; 2]> {
    let mut table = String::new();
    let mut viewer = Vec::new();
    let mut buffers = Vec::new();
    let mut peaks = Vec::new();
    for (name, title) in [
        ("spam", "Spambase"),
        ("digits", "Digits"),
        ("msnbc", "MSNBC"),
    ] {
        let mut capacity = Group {
            title,
            bars: vec![],
        };
        let mut peak = Group {
            title,
            bars: vec![],
        };
        for fixture in inputs.iter().filter(|v| v["input"]["dataset"] == name) {
            let input = &fixture["input"];
            let model = model(input)?;
            let bytes = number(&fixture["buffer_bytes"])?;
            let mib = number(&fixture["peak_rss_bytes"])? / 1_048_576.;
            capacity.bars.push((model, bytes));
            peak.bars.push((model, mib));
            let count = grouped(input["rows"].as_u64().context("missing row count")?);
            writeln!(
                table,
                "**{title} · {model} · {count} rows · top {}**\n",
                input["k"]
            )?;
            writeln!(
                table,
                "Session buffers: {} bytes. Process peak for both APIs: {mib:.2} MiB.\n",
                grouped(bytes as u64)
            )?;
            table.push_str("| Input | Batch | Calls | Allocated bytes ↓ | Heap requests ↓ |\n| --- | ---: | ---: | ---: | ---: |\n");
            let mut costs = Vec::new();
            for c in rows
                .iter()
                .filter(|c| c["dataset"] == name && c["mode"] == input["mode"])
            {
                let route = route(c)?;
                let pair = |field: &str| -> Result<String> {
                    let count =
                        |i: usize| c[field][i].as_u64().map(grouped).context("missing cost");
                    Ok(format!("{} → {}", count(0)?, count(1)?))
                };
                let calls = grouped(c["calls"].as_u64().context("missing calls")?);
                writeln!(
                    table,
                    "| {route} | {} | {calls} | {} | {} |",
                    c["batch"],
                    pair("allocated_bytes")?,
                    pair("requests")?
                )?;
                costs.push(json!({"route":route,"batch":c["batch"],"calls":c["calls"],
                    "allocated_bytes":c["allocated_bytes"],"requests":c["requests"]}));
            }
            ensure!(costs.len() == 10);
            viewer.push(json!({"dataset":title,"mode":model,"rows":input["rows"],"k":input["k"],
                "buffer_bytes":fixture["buffer_bytes"],"peak_rss_bytes":fixture["peak_rss_bytes"],"cases":costs}));
            table.push('\n');
        }
        buffers.push(capacity);
        peaks.push(peak);
    }
    table.pop();
    generated("design/class-allocations.md", &table, write)?;
    generated(
        "design/class-allocations.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    Ok([
        panel(
            "Session bytes",
            "Reusable heap capacity · one caller",
            false,
            0,
            &buffers,
        )?,
        panel(
            "Peak RAM (MiB)",
            "One process · setup and both APIs",
            false,
            2,
            &peaks,
        )?,
    ])
}

pub(super) fn figures(
    dir: &Path,
    sections: Report,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let [fixed, lost] = readers(&sections, write)?;
    let report = class_session::verified(dir)?;
    ensure!(report["qualified"] == true && report["quiet"] == true);
    let rows = list(&report["cases"])?;
    let [buffers, peaks] = heap(rows, list(&report["inputs"])?, write)?;
    // The smallest lists keep the fixed session cost visible on a linear scale.
    let mut requests = vec![];
    let mut bytes = vec![];
    for (title, route, batch) in [
        ("Direct · 1", "row", 1),
        ("Dense · up to 32", "dense", 32),
        ("Dense · up to 512", "dense", 512),
    ] {
        let c = rows
            .iter()
            .find(|case| {
                case["dataset"] == "spam"
                    && case["mode"] == "scaled"
                    && case["route"] == route
                    && case["batch"] == batch
            })
            .context("missing scaled Spambase")?;
        let pair = |v: &Value| -> Result<Group> {
            Ok(Group {
                title,
                bars: vec![("Owned", number(&v[0])?), ("Session", number(&v[1])?)],
            })
        };
        bytes.push(pair(&c["allocated_bytes"])?);
        requests.push(pair(&c["requests"])?);
    }
    let subtitle = "Scaled Spambase · 425 rows · top 1";
    Ok(vec![
        ("section-fixed", fixed),
        ("section-lost", lost),
        ("class-buffers", buffers),
        ("class-peak", peaks),
        (
            "class-bytes",
            panel("Allocated bytes", subtitle, false, 0, &bytes)?,
        ),
        (
            "class-requests",
            panel("Heap requests", subtitle, false, 0, &requests)?,
        ),
    ])
}
