use super::{charts, stats::MEASURES};
use anyhow::{Context, Result};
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

pub(super) fn median(values: &mut [f64]) -> f64 {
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
    println!(
        "\nWarm calls · median across processes · latency ↓ lower is better · rows/s ↑ higher is better"
    );
    println!(
        "Task         Batch Model      p50 / p95 / p99 (µs per call)       Rows/s    Peak RAM ↓"
    );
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
            "{task:12} {batch:5} {model:10} {:8.3} / {:8.3} / {:8.3} {:11.0}  {:>12}",
            item["p50_us"].as_f64().context("missing p50")?,
            item["p95_us"].as_f64().context("missing p95")?,
            item["p99_us"].as_f64().context("missing p99")?,
            item["rows_per_second"].as_f64().context("missing rate")?,
            crate::ram_mib(&item["peak_rss_bytes"])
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

/// One process per fresh fit. A missing OS counter stays blank in the CSV.
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Fit {
    pub task: String,
    pub seed: u64,
    pub model: String,
    pub selected_round_or_epoch: u64,
    pub peak_rss_bytes: Option<u64>,
}

fn training_ram(out: &Path, pairs: &[Value], archived: bool) -> Result<String> {
    let mut writer = csv::Writer::from_writer(fs::File::create_new(out.join("fit-memory.csv"))?);
    let mut fits = Vec::new();
    println!("\nPeak training RAM ↓ · one fresh process per fit");
    println!("Task          Seed Model          Peak RAM");
    for pair in pairs {
        for model in ["TabRivet", "XGBoost"] {
            if archived && model == "XGBoost" {
                continue;
            }
            let fit = Fit {
                task: pair["task"].as_str().context("missing task")?.into(),
                seed: pair["seed"].as_u64().context("missing seed")?,
                model: model.into(),
                selected_round_or_epoch: pair[model].as_u64().context("missing selection")?,
                peak_rss_bytes: pair["fit_peak_rss_bytes"][model].as_u64(),
            };
            println!(
                "{:12} {:5} {:10} {:>12}",
                fit.task,
                fit.seed,
                fit.model,
                crate::ram_mib(&pair["fit_peak_rss_bytes"][model])
            );
            writer.serialize(&fit)?;
            fits.push(fit);
        }
    }
    writer.flush()?;
    let mut html = String::from(
        "<h2>Peak training RAM</h2><p>Peak RSS measures resident memory for the whole process through model saving, including libraries, input buffers and validation. Each bar shows the median of three independent fits.</p>",
    );
    let Some(svg) = charts::fit_ram(&fits)? else {
        html.push_str("<p>Some counters were unavailable. See fit-memory.csv for individual measurements.</p>");
        return Ok(html);
    };
    write!(html, "<div class='tr-figures'>{svg}</div>")?;
    Ok(html)
}

fn quality(pairs: &[Value], key: &str, archived: bool) -> Result<String> {
    let (label, purpose, count_key) = if key == "quality" {
        (
            "Validation",
            "These rows selected each model’s best epoch or tree round.",
            "rows",
        )
    } else {
        (
            "Held-out test",
            "These rows were scored after model selection.",
            "test_rows",
        )
    };
    let reference = if archived {
        "XGBoost (archived)"
    } else {
        "XGBoost"
    };
    let mut html = format!(
        r#"<h2>{label} quality</h2><p>{purpose} Each bar shows the median of three seeds.</p>
<div class="tr-figures">"#
    );
    for (_, svg) in charts::quality(pairs, key, archived)? {
        html.push_str(&svg);
    }
    html.push_str("</div>");
    if pairs.iter().any(|p| p["task"] != "regression") {
        html.push_str("<p><b>Log loss ↓</b> penalizes confident mistakes. <b>Accuracy ↑</b> counts the share correct. <b>Macro F1 ↑</b> gives each class equal weight when combining precision and recall.</p>");
    }
    write!(
        html,
        r#"<p>↓ Lower is better · ↑ Higher is better. Ranges show the lowest and highest scores across seeds when they differ at this precision.</p>
<div class="scroll"><table><thead><tr><th>Task</th><th>Metric</th><th>TabRivet</th><th>{reference}</th></tr></thead><tbody>"#
    )?;
    println!("\n{label} · median of three seeds · ↓ lower is better · ↑ higher is better");
    println!(
        "{:<20} {:<16} {:>10}   {reference}",
        "Task", "Metric", "TabRivet"
    );
    for (task, title) in [
        ("binary", "Iris · binary"),
        ("multiclass", "Iris · multiclass"),
        ("regression", "Bike Sharing"),
    ] {
        let Some(pair) = pairs.iter().find(|p| p["task"] == task) else {
            continue;
        };
        let rows = pair[count_key].as_u64().context("missing split size")?;
        anyhow::ensure!(
            pairs
                .iter()
                .filter(|p| p["task"] == task)
                .all(|p| p[count_key] == rows),
            "different {label} sizes across seeds"
        );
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
            write!(
                html,
                "<tr><th scope='row'>{title} <small>· {rows} rows</small></th><td>{name}</td>"
            )?;
            print!("{title:<20} {name:<16}");
            for (model, heading) in [("TabRivet", "TabRivet"), ("XGBoost", reference)] {
                let [low, mid, high] =
                    charts::scores(pairs, task, key, model, metric)?.map(|v| match metric {
                        "accuracy" => format!("{:.2}%", 100. * v),
                        "rmse" | "mae" => format!("{v:.2}"),
                        _ => format!("{v:.4}"),
                    });
                print!(" {mid:>10}  ");
                write!(html, "<td data-label='{heading}'>{mid}")?;
                if low != high {
                    write!(html, "<small>{low}–{high}</small>")?;
                }
                html.push_str("</td>");
            }
            println!();
            html.push_str("</tr>");
        }
    }
    if pairs.iter().any(|p| p["task"] == "regression") {
        println!("Bike Sharing: RMSE and MAE in rentals per hour.");
    }
    html.push_str("</tbody></table></div>");
    Ok(html)
}

pub fn write(out: &Path, manifest: &Value) -> Result<()> {
    let archived = manifest["archived_xgboost"] == true;
    let timed = manifest["quality_only"] == false;
    let note = if archived {
        "XGBoost 3.4.1 validation scores come from the archived December 13, 2026 run. No local XGBoost timings were measured."
    } else if !timed {
        "TabRivet and XGBoost 3.4.1 trees scored the same rows. Inference timing was skipped."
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
    let fresh = manifest["tabrivet_trainer"] == "rust";
    if !fresh {
        html.push_str("<p>Quality scores come from the saved model pairs supplied with <code>--reuse</code>.</p>");
    }
    if timed {
        write!(
            html,
            r#"<h2>Inference on repeated validation rows</h2>
<div class="tr-response"><template>{}</template></div>
<noscript>Open summary.csv to view measurements without JavaScript.</noscript>
<p>Each process measures loading and its first prediction separately, then makes {} warmup calls.
Throughput includes loop overhead and releasing outputs. Timings exclude CSV parsing and network traffic.</p>"#,
            escape(&fs::read_to_string(out.join("summary.csv"))?),
            super::WARMUP
        )?;
    }
    let pairs = manifest["pairs"].as_array().context("missing pairs")?;
    if !archived && pairs.iter().all(|p| p["test"].is_object()) {
        html.push_str(&quality(pairs, "test", false)?);
    }
    html.push_str(&quality(pairs, "quality", archived)?);
    if fresh {
        html.push_str(&training_ram(out, pairs, archived)?);
    }
    html.push_str("<footer><a href='manifest.json'>Run details and scores</a>");
    if fresh {
        html.push_str("<a href='fit-memory.csv'>RAM per fit</a>");
    }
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
