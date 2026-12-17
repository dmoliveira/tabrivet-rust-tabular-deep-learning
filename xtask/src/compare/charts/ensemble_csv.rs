//! Keep allocation probes and process medians distinct. The fixed panels
//! show the longer files; the tables and viewer include every control.
use super::{Group, generated, grouped, list, number, paired_costs, panel};
use crate::compare::paired::ensemble::shared::csv_costs;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn bars(title: &'static str, a: f64, b: f64) -> Group {
    Group {
        title,
        bars: vec![("Before", a), ("Reuse", b)],
    }
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = csv_costs::verified(dir)?;
    ensure!(report["adopt"] == true, "CSV allocation criteria not met");
    let study = list(&report["workloads"])?;
    let mut heap = String::from(
        "| File and models | Call | Requests ↓ | Saved per row | Allocated bytes ↓ | Pass? |\n| --- | --- | ---: | ---: | ---: | --- |\n",
    );
    let mut costs = String::from(
        "| File and models | Call | Measure ↓ | Before | Reuse | Paired change | Lower |\n| --- | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut flags = String::from(
        "| File and models | Call | Operation ms ↓ | Paired % | Faster | Speedup? | Flag |\n| --- | --- | ---: | ---: | ---: | --- | --- |\n",
    );
    let mut view = vec![];
    let mut calls = vec![];
    let mut traffic = vec![];
    let mut times = vec![];
    let mut peaks = vec![];
    let yes = |v: &Value| if v == true { "Yes" } else { "No" };
    let count = |v: &Value| v.as_u64().context("missing CSV count");
    for w in study {
        let j = &w["job"];
        let name = if j["dataset"] == "spam" {
            "Spambase"
        } else {
            "Digits"
        };
        let (models, suffix) = match j["mode"].as_str() {
            Some("solo") => ("1 loaded", " · Solo"),
            Some("stream") => ("3 streamed", " · Stream"),
            _ if j["copies"] == 32 => ("3 loaded ×32", " ×32"),
            _ => ("3 loaded", ""),
        };
        let kind = if j["export"] == true {
            "Export"
        } else {
            "Summary"
        };
        let file = format!("{name} · {models}");
        let rows = number(&j["rows"])?;
        let [a, b] = [count(&w["requests"][0])?, count(&w["requests"][1])?];
        let [x, y] = [
            count(&w["allocated_bytes"][0])?,
            count(&w["allocated_bytes"][1])?,
        ];
        writeln!(
            heap,
            "| {file} | {kind} | {} → {} | {:.3} | {} → {} | {} |",
            grouped(a),
            grouped(b),
            (a as f64 - b as f64) / rows,
            grouped(x),
            grouped(y),
            yes(&w["heap_ok"])
        )?;
        paired_costs(
            &mut costs,
            w,
            &format!("{file} | {kind} | "),
            "Operation ms ↓",
        )?;
        let time = &w["operation_ms"];
        let ram = &w["peak_mib"];
        let flag = match (w["time_flag"] == true, w["peak_flag"] == true) {
            (true, true) => "Time, RAM",
            (true, false) => "Time",
            (false, true) => "RAM",
            _ => "—",
        };
        writeln!(
            flags,
            "| {file} | {kind} | {:.3} → {:.3} | {:+.2}% | {}/6 | {} | {flag} |",
            number(&time["previous"])?,
            number(&time["current"])?,
            number(&w["paired_percent"])?,
            time["wins"],
            yes(&w["faster"])
        )?;
        view.push(
            json!({"name":format!("{name}{suffix} · {kind}"),"models":models,
            "primary": j == &report["primary"]["job"],
            "rows":j["rows"], "requests":[a,b], "bytes":[x,y],
            "operation_ms":time, "peak_mib":ram, "wall_ms":w["wall_ms"]}),
        );
        if j["copies"] == 32 {
            let title = match (name, kind) {
                ("Spambase", "Summary") => "Spambase · summary",
                ("Spambase", _) => "Spambase · export",
                (_, "Summary") => "Digits · summary",
                _ => "Digits · export",
            };
            calls.push(bars(title, a as f64, b as f64));
            traffic.push(bars(title, x as f64 / 1_048_576., y as f64 / 1_048_576.));
            times.push(bars(
                title,
                number(&time["previous"])?,
                number(&time["current"])?,
            ));
            peaks.push(bars(
                title,
                number(&ram["previous"])?,
                number(&ram["current"])?,
            ));
        }
    }
    ensure!(calls.len() == 4 && view.len() == 16);
    generated("design/ensemble-csv-heap.md", &heap, write)?;
    generated("design/ensemble-csv-costs.md", &costs, write)?;
    generated("design/ensemble-csv-flags.md", &flags, write)?;
    generated(
        "design/ensemble-csv.json",
        &format!("{}\n", json!(view)),
        write,
    )?;
    generated(
        "design/ensemble-queues.json",
        &format!("{}\n", report["examples"]["spam"]),
        write,
    )?;
    let measure = "Three loaded models · 32 copies per file";
    Ok(vec![
        (
            "ensemble-csv-requests",
            panel("Heap requests", measure, false, 0, &calls)?,
        ),
        (
            "ensemble-csv-bytes",
            panel("Allocated (MiB)", measure, false, 3, &traffic)?,
        ),
        (
            "ensemble-csv-time",
            panel("Operation (ms)", measure, false, 2, &times)?,
        ),
        (
            "ensemble-csv-ram",
            panel("Peak RAM (MiB)", measure, false, 3, &peaks)?,
        ),
    ])
}
