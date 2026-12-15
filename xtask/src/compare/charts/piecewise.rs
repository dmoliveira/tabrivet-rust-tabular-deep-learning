//! The same audited per-seed and per-process observations feed the terminal,
//! the static tables, and the interactive comparisons.
use super::{Group, generated, grouped, number, panel};
use crate::compare::paired::piecewise;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn label(key: &Value) -> Result<&'static str> {
    Ok(match key.as_str() {
        Some("scalar") => "Scalar",
        Some("pad5") => "Pad 5",
        Some("pad9") => "Pad 9",
        Some("ramp5") => "Ramp 5",
        Some("ramp9") => "Ramp 9",
        _ => anyhow::bail!("unknown encoding {key}"),
    })
}

fn list(value: &Value) -> Result<&[Value]> {
    Ok(value.as_array().context("missing study rows")?)
}

fn plot(ex: &Value, value: impl Fn(&Value) -> &Value) -> Result<Vec<Group>> {
    let mut groups = Vec::new();
    for (engine, title) in list(&ex["engines"])?.iter().zip(["TabRivet", "XGBoost"]) {
        ensure!(engine["engine"] == title);
        let mut bars = Vec::new();
        for row in list(&engine["designs"])? {
            bars.push((label(&row["encoding"])?, number(value(row))?));
        }
        groups.push(Group { title, bars });
    }
    Ok(groups)
}

// Use the shared paired-fit viewer's units: milliseconds, bytes, microseconds.
fn view(row: &Value, engine: &str) -> Result<Value> {
    let seeds = list(&row["seeds"])?;
    let column = |f: fn(&Value) -> &Value| seeds.iter().map(f).collect::<Vec<_>>();
    let ms = |key: &str| {
        seeds
            .iter()
            .map(|s| Ok(1000. * number(&s[key]["wall_seconds"])?))
            .collect::<Result<Vec<_>>>()
    };
    let requests: Vec<_> = list(&row["serving"]["rounds"])?.iter().map(|r|
        json!({"p50":r["p50"], "p95":r["p95"], "p99":r["p99"], "rate":r["rate"], "peak":r["peak"]})
    ).collect();
    Ok(json!({
        "engine":engine, "name":label(&row["encoding"])?,
        "validation":column(|s| &s["validation"]["score"]),
        "test":column(|s| &s["test"]["score"]),
        "fit":ms("fit")?, "fit_peak":column(|s| &s["fit"]["peak_rss_bytes"]),
        "export":ms("test_export")?, "export_peak":column(|s| &s["test_export"]["peak_rss_bytes"]),
        "model":column(|s| &s["model_bytes"]), "requests":requests
    }))
}

fn quality(ex: &Value, write_files: bool) -> Result<Value> {
    let dataset = ex["dataset"].as_str().context("missing dataset")?;
    let (primary, columns): (&str, &[_]) = match dataset {
        "airfoil" => (
            "RMSE ↓",
            &[
                ("rmse", "RMSE ↓"),
                ("mae", "MAE ↓"),
                ("sweep_rmse", "Sweep RMSE ↓"),
            ],
        ),
        "abalone" => ("RMSE ↓", &[("rmse", "RMSE ↓"), ("mae", "MAE ↓")]),
        "bank" => (
            "Loss ↓",
            &[
                ("log_loss", "Loss ↓"),
                ("average_precision", "AP ↑"),
                ("roc_auc", "AUC ↑"),
                ("brier_score", "Brier ↓"),
            ],
        ),
        _ => anyhow::bail!("unknown dataset"),
    };
    let key = columns[0].0;
    let mut table = format!("| Learner | Design | Validation {primary} |");
    for &(_, metric) in columns {
        write!(table, " Test {metric} |")?;
    }
    writeln!(
        table,
        "\n| --- | --- | ---: |{}",
        " ---: |".repeat(columns.len())
    )?;
    let mut paired = String::from(
        "| Learner | Design | Steps (42 / 7 / 123) | Δ 42 | Δ 7 | Δ 123 | Mean Δ | Δ vs pad |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut rows = Vec::new();
    let mut choices = json!({});
    for engine in list(&ex["engines"])? {
        let model = engine["engine"].as_str().context("missing learner")?;
        choices[model] = json!(label(&engine["selected"])?);
        for row in list(&engine["designs"])? {
            let name = label(&row["encoding"])?;
            let style = if row["encoding"] == engine["selected"] {
                "**"
            } else {
                ""
            };
            write!(
                table,
                "| {model} | {style}{name}{style} | {:.6} |",
                number(&row["validation"]["mean"][key])?
            )?;
            for &(k, _) in columns {
                write!(table, " {:.6} |", number(&row["test"]["mean"][k])?)?;
            }
            table.push('\n');
            let seeds = list(&row["seeds"])?;
            let steps = seeds
                .iter()
                .map(|s| s["selected"].to_string())
                .collect::<Vec<_>>()
                .join(" / ");
            write!(paired, "| {model} | {name} | {steps} |")?;
            for seed in seeds {
                write!(
                    paired,
                    " {:+.6} |",
                    number(&seed["test"]["minus_scalar"][key])?
                )?;
            }
            let pad = row["decision"]["primary_minus_pad"]
                .as_f64()
                .map_or_else(|| "—".into(), |x| format!("{x:+.6}"));
            writeln!(
                paired,
                " {:+.6} | {pad} |",
                number(&row["test"]["minus_scalar"][key])?
            )?;
            rows.push(view(row, model)?);
        }
    }
    generated(&format!("design/ramps-{dataset}.md"), &table, write_files)?;
    generated(
        &format!("design/ramps-{dataset}-pairs.md"),
        &paired,
        write_files,
    )?;
    Ok(json!({"key":dataset,"choices":choices, "rows":rows,
        "validation":ex["inputs"]["validation"]["rows"], "test":ex["inputs"]["test"]["rows"]}))
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = piecewise::verified(data)?;
    ensure!(study["fits"] == 72 && study["exports"] == 144 && study["timed_calls"] == 1_179_648);
    let experiments = list(&study["experiments"])?;
    let mut datasets = Vec::new();
    let mut edges = Vec::new();
    let mut fit = String::from(
        "| Dataset | Learner | Design | Fit ms ↓ | Peak MiB ↓ | Test ms ↓ | Peak MiB ↓ | Model bytes ↓ |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut serve = String::from(
        "| Dataset | Learner | Design | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Calls/s ↑ | Peak MiB ↓ |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut buffers = String::from(
        "| Dataset | Design | Inputs | Parameters | Batch bytes | Shuffle bytes |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    for (ex, name) in experiments.iter().zip(["Airfoil", "Abalone", "Bank"]) {
        let mut dataset = quality(ex, write)?;
        dataset["name"] = json!(name);
        datasets.push(dataset);
        let mut knots = json!({"name":name});
        for engine in list(&ex["engines"])? {
            let model = engine["engine"].as_str().context("missing learner")?;
            for row in list(&engine["designs"])? {
                let design = label(&row["encoding"])?;
                if model == "TabRivet" {
                    writeln!(
                        buffers,
                        "| {name} | {design} | {} | {} | {} | {} |",
                        row["inputs"],
                        row["parameters"],
                        row["buffers"]["batch_bytes"],
                        row["buffers"]["shuffle_bytes"]
                    )?;
                    if let Some(values) = row.get("edges") {
                        knots[row["encoding"].as_str().context("missing encoding")?] =
                            values.clone();
                    }
                }
                writeln!(
                    fit,
                    "| {name} | {model} | {design} | {:.2} | {:.3} | {:.2} | {:.3} | {} |",
                    number(&row["fit"]["wall_ms"])?,
                    number(&row["fit"]["peak_rss_mib"])?,
                    number(&row["test_export"]["wall_ms"])?,
                    number(&row["test_export"]["peak_rss_mib"])?,
                    grouped(row["model_bytes"].as_u64().context("missing model size")?)
                )?;
                let s = &row["serving"];
                writeln!(
                    serve,
                    "| {name} | {model} | {design} | {:.3} | {:.3} | {:.3} | {} | {:.3} |",
                    number(&s["p50_us"])?,
                    number(&s["p95_us"])?,
                    number(&s["p99_us"])?,
                    grouped(number(&s["calls_per_second"])?.round_ties_even() as u64),
                    number(&s["peak_rss_mib"])?
                )?;
            }
        }
        edges.push(knots);
    }
    generated("design/ramps-fit.md", &fit, write)?;
    generated("design/ramps-serve.md", &serve, write)?;
    generated("design/ramps-buffers.md", &buffers, write)?;
    generated(
        "design/ramps-edges.json",
        &format!("{}\n", json!(edges)),
        write,
    )?;
    generated(
        "design/ramps-view.json",
        &format!("{}\n", json!({"datasets":datasets})),
        write,
    )?;
    let [air, shell, bank] = experiments else {
        anyhow::bail!("missing results")
    };
    let calls = "Abalone · one encoded row · seed 42";
    Ok(vec![
        (
            "ramps-airfoil",
            panel(
                "RMSE (dB)",
                "Airfoil · 309 test rows · mean of three seeds",
                false,
                5,
                &plot(air, |r| &r["test"]["mean"]["rmse"])?,
            )?,
        ),
        (
            "ramps-abalone",
            panel(
                "RMSE (rings)",
                "Abalone · 664 test rows · mean of three seeds",
                false,
                5,
                &plot(shell, |r| &r["test"]["mean"]["rmse"])?,
            )?,
        ),
        (
            "ramps-bank",
            panel(
                "Log loss (nats)",
                "Bank · 8,238 test rows · mean of three seeds",
                false,
                5,
                &plot(bank, |r| &r["test"]["mean"]["log_loss"])?,
            )?,
        ),
        (
            "ramps-ap",
            panel(
                "Average precision",
                "Bank · 8,238 test rows · mean of three seeds",
                true,
                5,
                &plot(bank, |r| &r["test"]["mean"]["average_precision"])?,
            )?,
        ),
        (
            "ramps-p95",
            panel(
                "Warm p95 (µs)",
                calls,
                false,
                3,
                &plot(shell, |r| &r["serving"]["p95_us"])?,
            )?,
        ),
        (
            "ramps-ram",
            panel(
                "Peak RAM (MiB)",
                calls,
                false,
                3,
                &plot(shell, |r| &r["serving"]["peak_rss_mib"])?,
            )?,
        ),
    ])
}
