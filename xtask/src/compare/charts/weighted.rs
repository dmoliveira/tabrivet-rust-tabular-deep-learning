//! Both populations use the same predictions. Keep averages of scores
//! distinct from scores of averaged predictions in every representation.
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::paired::ensemble::weighted;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const TASKS: [(&str, &str); 3] = [
    ("airfoil", "Airfoil"),
    ("spam", "Spambase"),
    ("digits", "Digits"),
];
const NAMES: [&str; 6] = [
    "Seed 42",
    "Seed 7",
    "Seed 123",
    "Mean score",
    "Mean prediction",
    "XGBoost",
];

fn task(study: &Value, key: &str, title: &str, write: bool) -> Result<Value> {
    let processes = list(&study["archive"]["processes"])?;
    let sound = key == "airfoil";
    let metrics = if sound {
        [
            ("rmse", "RMSE (dB) ↓"),
            ("mae", "MAE (dB) ↓"),
            ("r2", "R² ↑"),
        ]
    } else {
        [
            ("log_loss", "Log loss ↓"),
            ("accuracy", "Accuracy ↑"),
            ("macro_f1", "Macro F1 ↑"),
        ]
    };
    let votes = ["Row", if sound { "Sweep" } else { "Class" }];
    let mut table = format!(
        "| Split | Vote | Method | {} | {} | {} |\n| --- | --- | --- | ---: | ---: | ---: |\n",
        metrics[0].1, metrics[1].1, metrics[2].1
    );
    let mut populations = vec![];
    for split in ["validation", "test"] {
        for (i, vote) in votes.into_iter().enumerate() {
            let equal = i == 1;
            let mut models = list(&study["quality"])?
                .iter()
                .filter(|r| r["dataset"] == key && r["split"] == split && r["equal"] == equal);
            let native = models.next().context("missing TabRivet")?;
            let trees = models.next().context("missing XGBoost")?;
            ensure!(
                models.next().is_none()
                    && native["engine"] == "TabRivet"
                    && trees["engine"] == "XGBoost"
            );
            let read = |m: &Value, index: usize| -> Result<&Value> {
                let id = m["indices"][index].as_u64().context("missing score")? as usize;
                Ok(&processes[id]["report"])
            };
            let first = read(native, 0)?;
            let tree = read(trees, 0)?;
            for (k, _) in metrics {
                for n in 1..=3 {
                    ensure!(
                        (number(&read(trees, n)?[k])? - number(&tree[k])?).abs() <= 1e-12,
                        "only combine matching tree scores"
                    );
                }
            }
            let scores = [
                first,
                read(native, 1)?,
                read(native, 2)?,
                &native["mean_of_scores"],
                read(native, 3)?,
                tree,
            ];
            let mut rows = vec![];
            for (name, s) in NAMES.into_iter().zip(scores) {
                let [a, b, c] = metrics.map(|(k, _)| number(&s[k]));
                let values = [a?, b?, c?];
                write!(table, "| {split} | {vote} | {name} |")?;
                for x in values {
                    ensure!(x >= 0., "viewer requires nonnegative observations");
                    write!(table, " {x:.6} |")?;
                }
                writeln!(table)?;
                rows.push(values);
            }
            populations.push(json!({"split":split, "vote":vote, "scores":rows,
                "rows":first["rows"], "mass":first["weight_sum"], "effective":first["effective_rows"]}));
        }
    }
    generated(&format!("design/weighted-{key}.md"), &table, write)?;
    Ok(json!({"dataset":title, "metrics":metrics.map(|m|m.1), "populations":populations}))
}

fn primary(task: &Value, split: &str, indices: [usize; 3]) -> Result<Vec<Group>> {
    list(&task["populations"])?
        .iter()
        .filter(|p| p["split"] == split)
        .map(|p| {
            let title = if p["vote"] == "Row" {
                "One vote per row"
            } else {
                "One vote per class"
            };
            let bars = indices
                .into_iter()
                .map(|i| {
                    let name = if i == 4 { "Mean" } else { NAMES[i] };
                    Ok((name, number(&p["scores"][i][0])?))
                })
                .collect::<Result<_>>()?;
            Ok(Group { title, bars })
        })
        .collect()
}

fn costs(study: &Value, write: bool) -> Result<[Vec<Group>; 4]> {
    let mut plots = std::array::from_fn(|_| Vec::new());
    let mut time = String::from(
        "| Data | Command | Rows | Wall ms ↓ | Paired Δ ms | Faster | Scoring ms ↓ | Paired Δ ms |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut ram = String::from(
        "| Data | Command | Peak bytes ↓ | Peak MiB ↓ | Paired Δ bytes | Lower |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    for (key, title) in TASKS {
        for (i, source) in ["model", "csv"].into_iter().enumerate() {
            let c = list(&study["costs"])?
                .iter()
                .find(|c| c["dataset"] == key && c["source"] == source)
                .context("missing paired costs")?;
            let pair = |field: &str| -> Result<[f64; 2]> {
                Ok([
                    number(&c[field]["previous"])?,
                    number(&c[field]["current"])?,
                ])
            };
            let [a, b] = pair("wall_ms")?;
            let [x, y] = pair("peak_mib")?;
            let [u, v] = pair("peak_bytes")?.map(|n| grouped(n as u64));
            let delta = |field: &str| number(&c[field]["paired_delta"]);
            let inner = if source == "csv" {
                let [m, n] = pair("operation_ms")?;
                format!("{m:.3} → {n:.3} | {:+.3}", delta("operation_ms")?)
            } else {
                ensure!(c["operation_ms"].is_null());
                "— | —".to_string()
            };
            let label = if source == "csv" { "CSV" } else { "Model" };
            writeln!(
                time,
                "| {title} | {label} | {} | {a:.3} → {b:.3} | {:+.3} | {}/6 | {inner} |",
                grouped(c["rows"].as_u64().context("rows")?),
                delta("wall_ms")?,
                c["wall_ms"]["wins"]
            )?;
            writeln!(
                ram,
                "| {title} | {label} | {u} → {v} | {x:.3} → {y:.3} | {:+.0} | {}/6 |",
                delta("peak_bytes")?,
                c["peak_bytes"]["wins"]
            )?;
            for (index, old, new) in [(2 * i, a, b), (2 * i + 1, x, y)] {
                plots[index].push(Group {
                    title,
                    bars: vec![("All rows", old), ("Weighted", new)],
                });
            }
        }
    }
    generated("design/weighted-time.md", &time, write)?;
    generated("design/weighted-ram.md", &ram, write)?;
    Ok(plots)
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = weighted::verified(data)?;
    let tasks = TASKS
        .into_iter()
        .map(|(k, t)| task(&study, k, t, write))
        .collect::<Result<Vec<_>>>()?;
    let view = json!({"methods":NAMES,"tasks":tasks});
    generated("design/weighted-view.json", &format!("{view}\n"), write)?;
    let [model, memory, csv, csv_memory] = costs(&study, write)?;
    let direct = "Model · validation ×64 · six process pairs";
    let exported = "CSV · validation ×64 · six process pairs";
    Ok(vec![
        (
            "weighted-spam",
            panel(
                "Log loss",
                "Spambase · validation · TabRivet",
                false,
                5,
                &primary(&tasks[1], "validation", [0, 2, 4])?,
            )?,
        ),
        (
            "weighted-digits",
            panel(
                "Log loss",
                "Digits · test · TabRivet and XGBoost",
                false,
                5,
                &primary(&tasks[2], "test", [0, 4, 5])?,
            )?,
        ),
        (
            "weighted-time",
            panel("Wall time (ms)", direct, false, 3, &model)?,
        ),
        (
            "weighted-ram",
            panel("Peak RAM (MiB)", direct, false, 3, &memory)?,
        ),
        (
            "weighted-csv-time",
            panel("Wall time (ms)", exported, false, 3, &csv)?,
        ),
        (
            "weighted-csv-ram",
            panel("Peak RAM (MiB)", exported, false, 3, &csv_memory)?,
        ),
    ])
}
