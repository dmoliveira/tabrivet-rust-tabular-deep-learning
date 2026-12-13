use super::stats::MEASURES;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt::Write, fs, path::Path};

fn csv(path: &Path, columns: &[&str], data: &[Value]) -> Result<()> {
    let mut out = csv::Writer::from_writer(fs::File::create_new(path)?);
    out.write_record(columns)?;
    for row in data {
        out.write_record(columns.iter().map(|&name| match &row[name] {
            Value::Null => String::new(),
            Value::String(s) => s.clone(),
            v => v.to_string(),
        }))?;
    }
    out.flush()?;
    Ok(())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.
}

pub fn timings(out: &Path, records: &[Value]) -> Result<()> {
    let mut columns = vec![
        "task",
        "seed",
        "trial",
        "batch",
        "model",
        "selected_round_or_epoch",
        "warmup",
        "calls",
    ];
    columns.extend_from_slice(MEASURES);
    columns.extend(["wall_ns", "max_abs_error"]);
    if records
        .first()
        .is_some_and(|row| row["peak_cgroup_bytes"].is_number())
    {
        columns.extend(["peak_cgroup_bytes", "oom", "oom_kill"]);
    }
    csv(&out.join("timings.csv"), &columns, records)?;
    let mut groups = BTreeMap::new();
    for row in records {
        let key = (
            row["task"].as_str().unwrap(),
            row["batch"].as_u64().unwrap(),
            row["model"].as_str().unwrap(),
        );
        groups.entry(key).or_insert_with(Vec::new).push(row);
    }
    let mut summary = Vec::new();
    for ((task, batch, model), rows) in groups {
        let n = rows.len();
        let mut item = json!({"task":task,"batch":batch,"model":model,"processes":n,
            "samples":rows.iter().map(|r| r["calls"].as_u64().unwrap()).sum::<u64>()});
        for &key in MEASURES {
            let mut values: Vec<_> = rows.iter().filter_map(|r| r[key].as_f64()).collect();
            if values.len() != n {
                continue;
            }
            item[key] = json!(median(&mut values));
            if key == "p99_us" {
                item["min_p99_us"] = json!(values[0]);
                item["max_p99_us"] = json!(values[n - 1]);
            }
        }
        println!(
            "{task:12} {batch:4} {model:10} p50/p95/p99: {}/{}/{} µs · {} rows/s",
            item["p50_us"], item["p95_us"], item["p99_us"], item["rows_per_second"]
        );
        summary.push(item);
    }
    let mut columns = vec!["task", "batch", "model", "processes", "samples"];
    columns.extend_from_slice(MEASURES);
    columns.extend(["min_p99_us", "max_p99_us"]);
    csv(&out.join("summary.csv"), &columns, &summary)
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn quality(pairs: &[Value], key: &str, archived: bool) -> Result<String> {
    let label = if key == "quality" {
        "Validation"
    } else {
        "Held-out test"
    };
    let reference = if archived {
        "XGBoost (archived)"
    } else {
        "XGBoost"
    };
    let mut html = format!(
        r#"<h2>{label} quality</h2>
<p>Median across the three training seeds. Bike Sharing errors are rentals per hour.</p>
<div class="scroll"><table><thead><tr><th>Task</th><th>Metric</th><th>TabRivet</th><th>{reference}</th></tr></thead><tbody>"#
    );
    for (task, title) in [
        ("binary", "Iris · binary"),
        ("multiclass", "Iris · multiclass"),
        ("regression", "Bike Sharing"),
    ] {
        let selected: Vec<_> = pairs.iter().filter(|p| p["task"] == task).collect();
        if selected.is_empty() {
            continue;
        }
        ensure!(selected.len() == 3, "expected three seeds");
        for (metric, name) in [
            ("log_loss", "Log loss ↓"),
            ("accuracy", "Accuracy ↑"),
            ("macro_f1", "Macro F1 ↑"),
            ("rmse", "RMSE ↓"),
            ("mae", "MAE ↓"),
        ] {
            if (task == "regression") != matches!(metric, "rmse" | "mae") {
                continue;
            }
            write!(html, "<tr><th scope='row'>{title}</th><td>{name}</td>")?;
            for model in ["TabRivet", "XGBoost"] {
                let mut values = selected
                    .iter()
                    .map(|p| {
                        p[key][model][metric]
                            .as_f64()
                            .context("missing quality value")
                    })
                    .collect::<Result<Vec<_>>>()?;
                write!(
                    html,
                    "<td data-label='{model}'>{:.5}</td>",
                    median(&mut values)
                )?;
            }
            html.push_str("</tr>");
        }
    }
    html.push_str("</tbody></table></div>");
    Ok(html)
}

pub fn write(out: &Path, manifest: &Value) -> Result<()> {
    let archived = manifest["archived_xgboost"] == true;
    let note = if archived {
        "XGBoost 3.4.1 validation scores come from the archived December 13, 2026 run. No local XGBoost timings were measured."
    } else {
        "XGBoost 3.4.1 uses boosted trees. The Rust binding constructs a fresh DMatrix for each timed request."
    };
    let mut html = format!(
        r#"<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark"><title>TabRivet · Local benchmark</title>
<style>{}</style><body class="tr-report"><main>
<header><div class="brand">TabRivet <span>/</span> Local benchmark</div>
<h1>CPU results</h1><p>{} · {} · One thread · One caller</p></header><p>{note}</p>"#,
        include_str!("../../../design/response.css"),
        escape(manifest["cpu"].as_str().unwrap()),
        std::env::consts::OS
    );
    let timed = manifest["quality_only"] == false;
    if timed {
        write!(
            html,
            r#"<div class="tr-response"><template>{}</template></div>
<noscript>Open summary.csv to view measurements without JavaScript.</noscript>
<p>Each process measures loading and its first prediction separately, then makes {} warmup calls.
The chart shows medians across processes. Throughput includes loop overhead and releasing outputs.
Peak RSS includes the runtime, buffers and prediction checks.</p>"#,
            escape(&fs::read_to_string(out.join("summary.csv"))?),
            super::WARMUP
        )?;
    }
    let pairs = manifest["pairs"].as_array().context("missing pairs")?;
    html.push_str(&quality(pairs, "quality", archived)?);
    if !archived && pairs.iter().all(|p| p["test"].is_object()) {
        html.push_str(&quality(pairs, "test", false)?);
    }
    html.push_str("<footer><a href='manifest.json'>Run details and scores</a>");
    if timed {
        html.push_str("<a href='timings.csv'>Processes</a><a href='summary.csv'>Summary</a><a href='samples.jsonl.gz'>Raw samples</a>");
    }
    write!(
        html,
        "</footer></main><script>{}</script></body></html>",
        include_str!("../../../design/response.js")
    )?;
    fs::write(out.join("report.html"), html)?;
    Ok(())
}
