//! Paired forecasts, training observations and six-round serving costs use
//! separate denominators. Never average the two datasets or the two splits.
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::paired::ensemble::temperature;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const DATA: [&str; 2] = ["Spambase", "Digits"];
const SEEDS: [&str; 4] = ["Seed 42", "Seed 7", "Seed 123", "Mean"];
const MODES: [(&str, &str); 3] = [
    ("raw", "Raw"),
    ("scaled", "Scaled"),
    ("sklearn", "scikit-learn"),
];
const MEASURES: [(&str, &str, usize); 7] = [
    ("p50_us", "Batch p50 µs ↓", 3),
    ("p95_us", "Batch p95 µs ↓", 3),
    ("p99_us", "Batch p99 µs ↓", 3),
    ("rows_per_second", "Rows/s ↑", 1),
    ("load_us", "Load µs ↓", 3),
    ("wall_ms", "Wall ms ↓", 3),
    ("peak_mib", "Peak MiB ↓", 3),
];

fn fits(cases: &[Value], write: bool) -> Result<()> {
    let mut costs = String::from(
        "| Dataset · seed | Epoch / run | Train ms ↓ | Peak MiB ↓ | Model bytes ↓ | Fit T ms ↓ | Fit wall ms ↓ | Peak MiB ↓ | JSON bytes ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut comparison = String::from(
        "| Dataset · seed | Native T | scikit-learn T | Max Δp · calibration | Max Δp · test | Test log loss ↓ · native | Test log loss ↓ · scikit-learn |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut parts = String::from(
        "| Dataset · seed | Errors | Correct guesses · loss ↓ | Mistakes · loss ↓ | Total log loss ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let peak = |p: &Value| {
        p["peak_rss_bytes"]
            .as_u64()
            .map_or("unavailable".into(), |b| {
                format!("{:.3}", b as f64 / 1_048_576.)
            })
    };
    for (i, c) in cases.iter().enumerate() {
        let label = format!("{} · {}", DATA[i / 3], c["seed"]);
        let contribution = &c["contributions"];
        writeln!(
            parts,
            "| {label} | {} / {} | {:.6} → {:.6} | {:.6} → {:.6} | {:.6} → {:.6} |",
            contribution["misses"],
            contribution["rows"],
            number(&contribution["raw"][0])?,
            number(&contribution["scaled"][0])?,
            number(&contribution["raw"][1])?,
            number(&contribution["scaled"][1])?,
            number(&c["test"]["raw"]["log_loss"])?,
            number(&c["test"]["scaled"]["log_loss"])?
        )?;
        let count = |k: &str| c[k].as_u64().map(grouped).context("missing byte count");
        writeln!(
            costs,
            "| {label} | {} / {} | {:.3} | {} | {} | {:.3} | {:.3} | {} | {} |",
            c["selected_epoch"],
            c["epochs"],
            number(&c["train"]["wall_seconds"])? * 1000.,
            peak(&c["train"]),
            count("model_bytes")?,
            number(&c["fit_seconds"])? * 1000.,
            number(&c["calibrate"]["wall_seconds"])? * 1000.,
            peak(&c["calibrate"]),
            count("sidecar_bytes")?
        )?;
        writeln!(
            comparison,
            "| {label} | {:.9} | {:.9} | {:.3e} | {:.3e} | {:.11} | {:.11} |",
            number(&c["temperature"])?,
            number(&c["sklearn_temperature"])?,
            number(&c["calibration"]["max_probability_delta"])?,
            number(&c["test"]["max_probability_delta"])?,
            number(&c["test"]["scaled"]["log_loss"])?,
            number(&c["test"]["sklearn"]["log_loss"])?
        )?;
    }
    generated("design/shared-temperature-parts.md", &parts, write)?;
    generated("design/shared-temperature-fits.md", &costs, write)?;
    generated("design/shared-temperature-reference.md", &comparison, write)
}

fn mean(rows: &[Value], split: &str) -> Result<Value> {
    let mut out = json!({});
    for (mode, _) in MODES {
        for key in ["log_loss", "brier_score", "accuracy", "ece"] {
            let sum = rows
                .iter()
                .map(|r| number(&r[split][mode][key]))
                .sum::<Result<f64>>()?;
            out[mode][key] = json!(sum / 3.);
        }
    }
    Ok(out)
}

fn quality(report: &Value, write: bool) -> Result<Vec<(&'static str, String)>> {
    let cases = list(&report["cases"])?;
    ensure!(cases.len() == 6);
    fits(cases, write)?;
    let mut viewer = Vec::new();
    let mut figures = Vec::new();
    for (split, path) in [
        ("test", "design/shared-temperature-test.md"),
        ("calibration", "design/shared-temperature-calibration.md"),
    ] {
        let mut scores = String::from(
            "| Dataset | Seed | Version | Log loss ↓ | Brier ↓ | Accuracy ↑ | ECE ↓ |\n| --- | --- | --- | ---: | ---: | ---: | ---: |\n",
        );
        for (i, rows) in cases.as_chunks::<3>().0.iter().enumerate() {
            let name = DATA[i];
            let avg = mean(rows, split)?;
            if split == "test" {
                let checked = &report["decisions"][i]["test"];
                ensure!(checked["raw"] == avg["raw"] && checked["scaled"] == avg["scaled"]);
            }
            let values: Vec<_> = rows.iter().map(|r| &r[split]).chain([&avg]).collect();
            for (seed, v) in SEEDS.into_iter().zip(&values) {
                for (mode, title) in MODES {
                    let r = &v[mode];
                    writeln!(
                        scores,
                        "| {name} | {seed} | {title} | {:.7} | {:.7} | {:.4}% | {:.4}% |",
                        number(&r["log_loss"])?,
                        number(&r["brier_score"])?,
                        number(&r["accuracy"])? * 100.,
                        number(&r["ece"])? * 100.
                    )?;
                }
            }
            let count = if split == "test" {
                rows[0]["contributions"]["rows"]
                    .as_u64()
                    .context("missing test rows")?
            } else {
                rows[0]["fit"]["rows"]
                    .as_u64()
                    .context("missing fit rows")?
            };
            viewer.push(
                json!({"name":name,"split":split,"rows":count,"scores":values,
                "temperatures":rows.iter().map(|r|&r["temperature"]).collect::<Vec<_>>()}),
            );
            if split != "test" {
                continue;
            }
            for (id, metric, title) in [
                (
                    ["temperature-spam-loss", "temperature-digits-loss"][i],
                    "log_loss",
                    "Log loss",
                ),
                (
                    ["temperature-spam-brier", "temperature-digits-brier"][i],
                    "brier_score",
                    "Brier score",
                ),
            ] {
                let groups = SEEDS
                    .into_iter()
                    .zip(&values)
                    .map(|(title, s)| {
                        Ok(Group {
                            title,
                            bars: vec![
                                ("Raw", number(&s["raw"][metric])?),
                                ("Scaled", number(&s["scaled"][metric])?),
                            ],
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let subtitle = format!("{name} · {} test rows per seed", grouped(count));
                figures.push((id, panel(title, &subtitle, false, 5, &groups)?));
            }
        }
        generated(path, &scores, write)?;
    }
    generated(
        "design/shared-temperature-quality.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    Ok(figures)
}

fn examples(examples: &[Value], write: bool) -> Result<()> {
    let mut table = String::from(
        "| Seed | Test row | True digit | Guess | T | First guess probability | True digit probability | Row log loss ↓ |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for model in examples {
        for sample in list(&model["examples"])? {
            let y = sample["actual"].as_u64().context("digit")? as usize;
            let winner = sample["winner"].as_u64().context("guess")? as usize;
            let a = number(&sample["raw"][y])?;
            let b = number(&sample["scaled"][y])?;
            let loss = |p: f64| -p.max(1e-15).ln();
            writeln!(
                table,
                "| {} | {} | {y} | {winner} | {:.5} | {:.6}% → {:.6}% | {:.6}% → {:.6}% | {:.9} → {:.9} |",
                model["seed"],
                sample["row"],
                number(&model["temperature"])?,
                100. * number(&sample["raw"][winner])?,
                100. * number(&sample["scaled"][winner])?,
                100. * a,
                100. * b,
                loss(a),
                loss(b)
            )?;
        }
    }
    generated("design/shared-temperature-digits.md", &table, write)?;
    generated(
        "design/shared-temperature-digits.json",
        &format!("{}\n", json!(examples)),
        write,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = temperature::comparison(dir)?;
    let mut figures = quality(&report, write)?;
    examples(list(&report["examples"])?, write)?;
    let workloads = list(&report["workloads"])?;
    let mut table = String::from(
        "| Dataset | Batch | Measure | Raw | Scaled | Paired Δ | Scaled better |\n| --- | ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    for (i, w) in workloads.iter().enumerate() {
        for (key, label, digits) in MEASURES {
            let m = &w[key];
            write!(table, "| {} | {} | {label} |", DATA[i / 2], w["batch_size"])?;
            if m.is_null() {
                ensure!(key == "peak_mib");
                table.push_str(" unavailable | unavailable | — | — |\n");
            } else {
                writeln!(
                    table,
                    " {:.digits$} | {:.digits$} | {:+.digits$} | {}/6 |",
                    number(&m["previous"])?,
                    number(&m["current"])?,
                    number(&m["paired_delta"])?,
                    m["wins"]
                )?;
            }
        }
    }
    generated("design/shared-temperature-serving.md", &table, write)?;
    generated(
        "design/shared-temperature-serving.json",
        &format!("{}\n", report["workloads"]),
        write,
    )?;
    for (id, key, title, digits, batch) in [
        ("temperature-one", "p99_us", "Batch p99 (µs)", 3, 1),
        ("temperature-many", "p99_us", "Batch p99 (µs)", 3, 32),
        (
            "temperature-rate",
            "rows_per_second",
            "Rows per second",
            0,
            0,
        ),
        ("temperature-peak", "peak_mib", "Peak RAM (MiB)", 3, 0),
    ] {
        let mut groups = vec![];
        for (i, w) in workloads.iter().enumerate() {
            if batch != 0 && w["batch_size"] != batch {
                continue;
            }
            let m = &w[key];
            let title = [
                "Spambase · batch 1",
                "Spambase · batch 32",
                "Digits · batch 1",
                "Digits · batch 32",
            ][i];
            if m.is_null() {
                groups.push(Group {
                    title: [
                        "Spam · 1 · unavailable",
                        "Spam · 32 · unavailable",
                        "Digits · 1 · unavailable",
                        "Digits · 32 · unavailable",
                    ][i],
                    bars: vec![],
                });
            } else {
                groups.push(Group {
                    title,
                    bars: vec![
                        ("Raw", number(&m["previous"])?),
                        ("Scaled", number(&m["current"])?),
                    ],
                });
            }
        }
        figures.push((
            id,
            panel(
                title,
                "Selection rows · six processes per version",
                key == "rows_per_second",
                digits,
                &groups,
            )?,
        ));
    }
    Ok(figures)
}
