//! A longer recommendation list and an optional CSV answer two different
//! questions. Use the same verified exports, but different units and scales.
use super::{Group, TASKS, bytes, generated, list, number, paired_costs, panel, scaled_panel};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::fmt::Write;

pub(in crate::compare::charts) fn figures(
    study: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let mut quality = String::from(
        "| Dataset | Top k | MAP ↑ | Recall ↑ | MRR ↑ | NDCG ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut sizes = String::from(
        "| Dataset | Rows | Temporary bytes | CSV · 42 | CSV · 7 | CSV · 123 |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut cost = String::from(
        "| Dataset | Five fits | Report only | With CSV | Paired Δ | Lower with CSV |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut map = vec![];
    let mut recall = vec![];
    let mut wall = vec![];
    let mut ram = vec![];
    for (i, (key, title, _)) in TASKS.into_iter().enumerate() {
        let row = &study["summaries"][i];
        ensure!(row["dataset"] == key);
        if key != "motion" {
            let mut maps = vec![];
            let mut recalls = vec![];
            for (p, label) in list(&row["at_k"])?
                .iter()
                .zip(["Top 1", "Top 3", "Top 5", "Top 10"])
            {
                let m = number(&p["map"])?;
                let r = number(&p["recall"])?;
                writeln!(
                    quality,
                    "| {title} | {} | {m:.6} | {r:.6} | {:.6} | {:.6} |",
                    p["k"],
                    number(&p["mrr"])?,
                    number(&p["ndcg"])?
                )?;
                maps.push((label, m));
                recalls.push((label, r));
            }
            map.push(Group { title, bars: maps });
            recall.push(Group {
                title,
                bars: recalls,
            });
        }
        write!(
            sizes,
            "| {title} | {} | {} |",
            bytes(&row["rows"])?,
            bytes(&row["logit_bytes"])?
        )?;
        for s in list(&row["seeds"])? {
            write!(sizes, " {} |", bytes(&s["file"]["bytes"])?)?;
        }
        sizes.push('\n');
        let c = &row["cost"];
        paired_costs(&mut cost, c, &format!("{title} | "))?;
        for (key, groups) in [("wall_ms", &mut wall), ("peak_mib", &mut ram)] {
            groups.push(Group {
                title,
                bars: vec![
                    ("Report only", number(&c[key]["previous"])?),
                    ("With CSV", number(&c[key]["current"])?),
                ],
            });
        }
    }
    generated("design/cv-export-scores.md", &quality, write)?;
    generated("design/cv-export-files.md", &sizes, write)?;
    generated("design/cv-export-costs.md", &cost, write)?;
    let lists = "Held-out queries · mean over three seeds";
    let jobs = "Five fits per command · six paired runs";
    Ok(vec![
        (
            "cv-export-map",
            scaled_panel("MAP", lists, true, 5, &map, 1.)?,
        ),
        (
            "cv-export-recall",
            scaled_panel("Recall", lists, true, 5, &recall, 1.)?,
        ),
        (
            "cv-export-time",
            panel("Wall time (ms)", jobs, false, 1, &wall)?,
        ),
        (
            "cv-export-ram",
            panel("Peak RAM (MiB)", jobs, false, 3, &ram)?,
        ),
    ])
}
