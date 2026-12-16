//! Native fold reports drive the viewer. Both models in the head-to-head
//! figures use the earlier paired exports and their original scoring rules.
pub(super) mod exports;
pub(super) mod stopping;

use super::{Group, generated, grouped, list, number, panel, scaled_panel};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::fmt::Write;

const TASKS: [(&str, &str, &str); 3] = [
    ("cars", "Cars", "queries"),
    ("restaurants", "Restaurants", "diners"),
    ("motion", "Motion", "windows"),
];
const CLASS: [(&str, &str); 3] = [
    ("log_loss", "Log loss ↓"),
    ("accuracy", "Accuracy ↑"),
    ("macro_f1", "Macro F1 ↑"),
];
const RANK: [(&str, &str); 2] = [("ndcg_at_10", "NDCG@10 ↑"), ("mrr_at_10", "MRR@10 ↑")];

fn pair(row: &Value, field: &str) -> Result<[f64; 2]> {
    Ok([
        number(&row["pooled"][field])?,
        number(&row["equal_fold"][field])?,
    ])
}

fn scores(table: &mut String, row: &Value, field: &str) -> Result<()> {
    let [a, b] = pair(row, field)?;
    writeln!(table, " {a:.6} | {b:.6} | {:+.6} |", b - a)?;
    Ok(())
}

fn bytes(v: &Value) -> Result<String> {
    Ok(grouped(v.as_u64().context("missing byte count")?))
}

fn paired_costs(table: &mut String, cost: &Value, prefix: &str) -> Result<()> {
    for (key, label, digits) in [
        ("wall_ms", "Wall ms ↓", 2),
        ("operation_ms", "CLI ms ↓", 2),
        ("peak_bytes", "Exit peak bytes ↓", 0),
        ("peak_mib", "Exit peak MiB ↓", 3),
    ] {
        let v = &cost[key];
        writeln!(
            table,
            "| {prefix}{label} | {:.digits$} | {:.digits$} | {:+.digits$} | {}/6 |",
            number(&v["previous"])?,
            number(&v["current"])?,
            number(&v["paired_delta"])?,
            v["wins"]
        )?;
    }
    Ok(())
}

fn tables(study: &Value, write: bool) -> Result<()> {
    let mut means = String::from(
        "| Dataset | Metric | Pooled | Fold mean | Δ |\n| --- | --- | ---: | ---: | ---: |\n",
    );
    let mut by_seed = String::from(
        "| Dataset | Metric | Seed | Pooled | Fold mean | Δ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut fits = String::from(
        "| Dataset | Seed | Fold | Outer rows | IDs | Best / run epochs | Selection | Outer |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut paired = String::from(
        "| Model | Metric | Pooled | Fold mean | Δ |\n| --- | --- | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Dataset | Wall ms ↓ | Exit peak bytes ↓ | MiB ↓ | Split bytes | Selection bytes |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut process = String::from(
        "| Dataset | Seed | Wall ms ↓ | Exit peak bytes ↓ | CLI ms ↓ | CLI peak bytes ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer = vec![];
    for (i, (key, title, unit)) in TASKS.into_iter().enumerate() {
        let summary = &study["summaries"][i];
        ensure!(summary["dataset"] == key);
        let metrics = if key == "motion" {
            &CLASS[..]
        } else {
            &RANK[..]
        };
        for &(field, label) in metrics {
            write!(means, "| {title} | {label} |")?;
            scores(&mut means, summary, field)?;
            for row in list(&summary["seeds"])? {
                write!(by_seed, "| {title} | {label} | {} |", row["seed"])?;
                scores(&mut by_seed, row, field)?;
            }
        }
        let c = &summary["cost"];
        writeln!(
            costs,
            "| {title} | {:.2} | {} | {:.3} | {} | {} |",
            number(&c["wall_ms"])?,
            bytes(&c["peak_bytes"])?,
            number(&c["peak_mib"])?,
            bytes(&c["split_bytes"])?,
            bytes(&c["selection_bytes"])?
        )?;
        let values = |row: &Value| {
            metrics
                .iter()
                .map(|(k, _)| number(&row[k]))
                .collect::<Result<Vec<_>>>()
        };
        let mut seeds = vec![];
        for run in list(&study["archive"]["processes"])?
            .iter()
            .filter(|r| r["dataset"] == key)
        {
            let r = &run["report"];
            let seed = &run["seed"];
            let p = &run["process"];
            writeln!(
                process,
                "| {title} | {seed} | {:.2} | {} | {:.2} | {} |",
                1000. * number(&p["wall_seconds"])?,
                bytes(&p["peak_rss_bytes"])?,
                1000. * number(&r["elapsed_seconds"])?,
                bytes(&r["peak_rss_bytes"])?
            )?;
            let mut folds = vec![];
            for f in list(&r["folds"])? {
                let outer = &f["outer"];
                let primary = metrics[0].0;
                writeln!(
                    fits,
                    "| {title} | {seed} | {} | {} | {} | {} / {} | {:.6} | {:.6} |",
                    f["fold"],
                    outer["rows"],
                    outer["groups"],
                    f["best_epoch"],
                    f["completed_epochs"],
                    number(&f["selection"][primary])?,
                    number(&f["metrics"][primary])?
                )?;
                folds.push(
                    json!({"epoch":f["best_epoch"],"rows":outer["rows"],"ids":outer["groups"],
                    "selection":values(&f["selection"])?,"outer":values(&f["metrics"])?}),
                );
            }
            seeds.push(json!({"seed":seed,"folds":folds,"pooled":values(&r["pooled"])?,"equal":values(&r["equal_fold"])?}));
        }
        viewer.push(json!({"title":title,"unit":unit,"seeds":seeds,
            "metrics":metrics.iter().map(|m|m.1).collect::<Vec<_>>()}));
    }
    for row in list(&study["previous_motion"])? {
        let name = row["engine"].as_str().context("paired model name")?;
        for (field, label) in CLASS {
            write!(paired, "| {name} | {label} |")?;
            scores(&mut paired, row, field)?;
        }
    }
    for (name, table) in [
        ("means", means),
        ("seeds", by_seed),
        ("fits", fits),
        ("paired", paired),
        ("costs", costs),
        ("processes", process),
    ] {
        generated(&format!("design/cv-{name}.md"), &table, write)?;
    }
    generated(
        "design/cv-view.json",
        &format!("{}\n", serde_json::to_string(&viewer)?),
        write,
    )
}

fn groups(rows: &Value, labels: [&'static str; 2], field: &str) -> Result<Vec<Group>> {
    labels
        .into_iter()
        .enumerate()
        .map(|(i, title)| {
            let [a, b] = pair(&rows[i], field)?;
            Ok(Group {
                title,
                bars: vec![("Pooled", a), ("Fold mean", b)],
            })
        })
        .collect()
}

pub(super) fn equal_groups(study: &Value, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut scores = String::from(
        "| Model | Seed | Log loss ↓ | Accuracy ↑ | Macro F1 ↑ | Mean of 17 F1s ↑ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut losses = vec![];
    let mut f1 = vec![];
    for (i, name) in ["TabRivet", "XGBoost"].into_iter().enumerate() {
        let engine = &study["quality"][i];
        ensure!(engine["engine"] == name);
        for row in list(&engine["seeds"])?.iter().chain([engine]) {
            let seed = row
                .get("seed")
                .map_or_else(|| "Mean".into(), Value::to_string);
            let p = &row["people"];
            writeln!(
                scores,
                "| {name} | {seed} | {:.6} | {:.6} | {:.6} | {:.6} |",
                number(&p["log_loss"])?,
                number(&p["accuracy"])?,
                number(&p["macro_f1"])?,
                number(&row["mean_person_f1"])?
            )?;
        }
        losses.push(Group {
            title: name,
            bars: vec![
                ("Windows", number(&engine["windows"]["log_loss"])?),
                ("People", number(&engine["people"]["log_loss"])?),
            ],
        });
        f1.push(Group {
            title: name,
            bars: vec![
                ("Pool counts", number(&engine["people"]["macro_f1"])?),
                ("Mean of F1s", number(&engine["mean_person_f1"])?),
            ],
        });
    }
    generated("design/cv-people.md", &scores, write)?;
    let cost = &study["cost"];
    let mut table = String::from(
        "| Five fits | CSV column | Automatic | Paired Δ | Lower with automatic |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    paired_costs(&mut table, cost, "")?;
    generated("design/cv-people-cost.md", &table, write)?;
    let bars = |key: &str| -> Result<_> {
        Ok([Group {
            title: "Whole process through exit",
            bars: vec![
                ("CSV column", number(&cost[key]["previous"])?),
                ("Automatic", number(&cost[key]["current"])?),
            ],
        }])
    };
    let title = "Five Motion fits · six process pairs";
    Ok(vec![
        (
            "cv-people-loss",
            panel(
                "Log loss",
                "5,962 windows · 17 people · three seeds",
                false,
                5,
                &losses,
            )?,
        ),
        (
            "cv-people-f1",
            scaled_panel(
                "Macro F1",
                "Equal people · two ways to combine F1",
                true,
                5,
                &f1,
                1.,
            )?,
        ),
        (
            "cv-people-time",
            panel("Wall time (ms)", title, false, 2, &bars("wall_ms")?)?,
        ),
        (
            "cv-people-ram",
            panel("Peak RAM (MiB)", title, false, 3, &bars("peak_mib")?)?,
        ),
    ])
}

pub(super) fn figures(study: &Value, write: bool) -> Result<Vec<(&'static str, String)>> {
    tables(study, write)?;
    let rank = |key| {
        groups(
            &study["summaries"],
            ["Cars · 32 queries", "Restaurants · 72 diners"],
            key,
        )
    };
    let motion = |key| groups(&study["previous_motion"], ["TabRivet", "XGBoost"], key);
    let cost = |key: &str| -> Result<[Group; 1]> {
        let bars = TASKS
            .iter()
            .enumerate()
            .map(|(i, &(_, label, _))| Ok((label, number(&study["summaries"][i]["cost"][key])?)))
            .collect::<Result<Vec<_>>>()?;
        Ok([Group {
            title: "Whole process through exit",
            bars,
        }])
    };
    let quality = "Held-out queries · mean over three seeds";
    let people = "5,962 windows · earlier paired exports";
    let resources = "Five fits per command · three-seed median";
    Ok(vec![
        (
            "cv-ndcg",
            scaled_panel("NDCG@10", quality, true, 5, &rank("ndcg_at_10")?, 1.)?,
        ),
        (
            "cv-mrr",
            scaled_panel("MRR@10", quality, true, 5, &rank("mrr_at_10")?, 1.)?,
        ),
        (
            "cv-loss",
            panel("Log loss", people, false, 5, &motion("log_loss")?)?,
        ),
        (
            "cv-f1",
            scaled_panel("Macro F1", people, true, 5, &motion("macro_f1")?, 1.)?,
        ),
        (
            "cv-wall",
            panel("Wall time (ms)", resources, false, 1, &cost("wall_ms")?)?,
        ),
        (
            "cv-ram",
            panel("Peak RAM (MiB)", resources, false, 3, &cost("peak_mib")?)?,
        ),
    ])
}
