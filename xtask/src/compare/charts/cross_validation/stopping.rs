//! Compare the two saved models on the same held-out groups, keeping
//! the checkpoint decisions and scores distinct from repeated timings.
use super::{
    CLASS, Group, RANK, TASKS, generated, list, number, paired_costs, panel, scaled_panel,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::fmt::Write;

fn bars(title: &'static str, a: &Value, b: &Value) -> Result<Group> {
    Ok(Group {
        title,
        bars: vec![("Margin 0", number(a)?), ("Margin 0.01", number(b)?)],
    })
}

pub(in crate::compare::charts) fn replay(
    study: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let mut table = String::from(
        "| Log | Four rules | Separate | One grid | Paired Δ | Grid lower |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut wall = vec![];
    let mut ram = vec![];
    for (row, (name, title)) in list(&study["summaries"])?.iter().zip([
        ("Restaurants", "Restaurant log · 16 epochs"),
        ("Synthetic", "Synthetic log · 100,000 epochs"),
    ]) {
        let cost = &row["cost"];
        paired_costs(&mut table, cost, &format!("{name} | "))?;
        for (k, groups) in [("wall_ms", &mut wall), ("peak_mib", &mut ram)] {
            groups.push(Group {
                title,
                bars: vec![
                    ("Separate", number(&cost[k]["previous"])?),
                    ("One grid", number(&cost[k]["current"])?),
                ],
            });
        }
    }
    generated("design/stopping-replay-costs.md", &table, write)?;
    let pairs = "Four previews · six measured pairs";
    Ok(vec![
        (
            "stopping-replay-time",
            panel("Wall time (ms)", pairs, false, 2, &wall)?,
        ),
        (
            "stopping-replay-ram",
            panel("Peak RAM (MiB)", pairs, false, 3, &ram)?,
        ),
    ])
}

pub(in crate::compare::charts) fn figures(
    study: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let mut scores = String::from(
        "| Dataset | Held-out metric | Margin 0 | Margin 0.01 | Δ |\n| --- | --- | ---: | ---: | ---: |\n",
    );
    let mut seeds = String::from(
        "| Dataset | Seed | Passes ↓ · 0 → 0.01 | Changed picks | Primary score | Margin 0 | Margin 0.01 |\n| --- | ---: | ---: | ---: | --- | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Dataset | Five fits | Margin 0 | Margin 0.01 | Paired Δ | Lower at 0.01 |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut epochs = vec![];
    let mut ranking = vec![];
    let mut wall = vec![];
    let mut ram = vec![];
    let mut viewer = vec![];
    for (i, (key, title, _)) in TASKS.into_iter().enumerate() {
        let row = &study["summaries"][i];
        ensure!(row["dataset"] == key);
        let metrics = if key == "motion" {
            &CLASS[..]
        } else {
            &RANK[..]
        };
        let (field, label) = metrics[0];
        let p = &row["pooled"];
        if key != "motion" {
            ranking.push(bars(title, &p[0][field], &p[1][field])?);
        }
        let e = &row["epochs"];
        epochs.push(bars(title, &e[0], &e[1])?);
        for &(k, metric) in metrics {
            let a = number(&p[0][k])?;
            let b = number(&p[1][k])?;
            writeln!(
                scores,
                "| {title} | {metric} | {a:.6} | {b:.6} | {:+.6} |",
                b - a
            )?;
        }
        let mut curves = vec![];
        for s in list(&row["seeds"])? {
            let pair = &s["pooled"];
            writeln!(
                seeds,
                "| {title} | {} | {} → {} | {}/5 | {label} | {:.6} | {:.6} |",
                s["seed"],
                s["epochs"][0],
                s["epochs"][1],
                s["changed"],
                number(&pair[0][field])?,
                number(&pair[1][field])?,
            )?;
            curves.push(json!({"seed":s["seed"],"folds":s["folds"]}));
        }
        viewer.push(
            json!({"title":title,"metric":label,"patience":row["patience"],
            "limit":row["limit"],"seeds":curves}),
        );
        let c = &row["cost"];
        paired_costs(&mut costs, c, &format!("{title} | "))?;
        for (k, groups) in [("wall_ms", &mut wall), ("peak_mib", &mut ram)] {
            groups.push(bars(title, &c[k]["previous"], &c[k]["current"])?);
        }
    }
    generated(
        "design/stopping-view.json",
        &format!("{}\n", serde_json::to_string(&viewer)?),
        write,
    )?;
    for (key, table) in [("scores", scores), ("seeds", seeds), ("costs", costs)] {
        generated(&format!("design/stopping-{key}.md"), &table, write)?;
    }
    let pairs = "Five fits per command · six measured pairs";
    Ok(vec![
        (
            "stopping-epochs",
            panel(
                "Training passes",
                "Total over 15 fits per setting",
                false,
                0,
                &epochs,
            )?,
        ),
        (
            "stopping-quality",
            scaled_panel(
                "NDCG@10",
                "Held-out queries · mean over three seeds",
                true,
                5,
                &ranking,
                1.,
            )?,
        ),
        (
            "stopping-time",
            panel("Wall time (ms)", pairs, false, 2, &wall)?,
        ),
        (
            "stopping-ram",
            panel("Peak RAM (MiB)", pairs, false, 3, &ram)?,
        ),
    ])
}
