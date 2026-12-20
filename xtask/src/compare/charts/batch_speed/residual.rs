//! Join the six untimed heap probes to the matching timed requests.
use super::{Study, generated, grouped, list, panel, rounds, speed, tables};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fmt::Write, path::Path};

fn heap(report: &Value, write: bool) -> Result<Vec<Value>> {
    let cases = list(&report["heap"]["cases"])?;
    let mut table = String::new();
    for (id, dataset) in [
        ("airfoil", "Airfoil"),
        ("spam", "Spambase"),
        ("digits", "Digits"),
    ] {
        writeln!(table, "**{dataset} · same costs on both builds**\n")?;
        table.push_str("| Output | Input · batch | Calls | Allocated bytes ↓ | Requests ↓ | Largest answer bytes ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n");
        for c in cases.iter().filter(|c| c["dataset"] == id) {
            let count = |key: &str| -> Result<String> {
                let pair = &c[key];
                ensure!(pair[0] == pair[1], "heap costs differ");
                Ok(grouped(pair[0].as_u64().context("heap count")?))
            };
            writeln!(
                table,
                "| {} | {} · {} | {} | {} | {} | {} |",
                Study::Residual.output(c)?,
                super::super::class_session::route(c)?,
                c["batch"],
                c["calls"],
                count("allocated_bytes")?,
                count("requests")?,
                count("max_answer_bytes")?
            )?;
        }
        table.push('\n');
    }
    table.pop();
    generated("design/residual-speed-heap.md", &table, write)?;
    let mut rows = list(&report["workloads"])?.to_vec();
    for (i, row) in rows.iter_mut().enumerate() {
        let c = cases
            .iter()
            .find(|c| {
                ["dataset", "scaled", "k", "route", "batch", "csv_sha256"]
                    .iter()
                    .all(|&key| c[key] == row[key])
            })
            .context("timing case without a matching heap pass")?;
        row["primary"] = (report["decision"]["primary"] == i).into();
        row["allocated_bytes"] = c["allocated_bytes"][0].clone();
        row["requests"] = c["requests"][0].clone();
    }
    Ok(rows)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = speed::verified_residual(dir)?;
    let rows = heap(&report, write)?;
    let study = Study::Residual;
    tables(&rows, study, write)?;
    let primary = rows
        .iter()
        .find(|w| w["primary"] == true)
        .context("primary projection")?;
    let request = |route: &str, batch: u64| {
        rows.iter()
            .find(|w| {
                w["dataset"] == "spam"
                    && w["scaled"] == true
                    && w["k"] == 1
                    && w["route"] == route
                    && w["batch"] == batch
            })
            .context("missing scaled shortlist")
    };
    let mut warm = Vec::new();
    let mut tail = Vec::new();
    for (route, title) in [("row", "Direct"), ("rows", "Rows"), ("csr", "CSR")] {
        let w = request(route, 1)?;
        warm.push(study.group(title, w, "warm_ns", 0.001)?);
        tail.push(study.group(title, w, "p99_ns", 0.001)?);
    }
    let mut rates = Vec::new();
    let mut peaks = Vec::new();
    for (route, title) in [("rows", "Rows"), ("csr", "CSR")] {
        let w = request(route, 32)?;
        rates.push(study.group(title, w, "rows_per_second", 1.)?);
        peaks.push(study.group(title, w, "peak_mib", 1.)?);
    }
    let one = "Spambase · Scaled · top 1 · one message";
    let batch = "Spambase · Scaled · top 1 · up to 32";
    let paired = "Spambase · Scaled · top 1 · Rows 32";
    Ok(vec![
        (
            "residual-warm",
            panel("Warm call (µs)", one, false, 4, &warm)?,
        ),
        ("residual-tail", panel("p99 (µs)", one, false, 4, &tail)?),
        ("residual-rate", panel("Rows/s", batch, true, 1, &rates)?),
        (
            "residual-peak",
            panel("Peak RAM (MiB)", batch, false, 3, &peaks)?,
        ),
        (
            "residual-rounds",
            rounds(study, primary, "warm_ns", "Warm call (µs)", paired)?,
        ),
        (
            "residual-p99",
            rounds(study, primary, "p99_ns", "p99 (µs)", paired)?,
        ),
    ])
}
