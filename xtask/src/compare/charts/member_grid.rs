use super::{Group, generated, grouped, panel, scaled_panel};
use crate::compare::paired::ensemble::member_grid;
use anyhow::Result;
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let trials = member_grid::verified(dir)?;
    let runs = trials.each_ref().map(|t| &t.runs);
    let mut summary = String::from("| Log loss ↓ | Single | Shared |\n| --- | ---: | ---: |\n");
    let mut loss = Vec::new();
    let mut hits = Vec::new();
    let mut table = String::from(
        "| Model | Seed | Log loss ↓ | Correct ↑ | Macro F1 ↑ | Best / run epochs | Fit s ↓ | File B ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (i, title) in ["Seed 42", "Seed 7", "Seed 123"].into_iter().enumerate() {
        let [a, b] = runs.map(|fits| fits[i].score);
        writeln!(summary, "| {title} | {a:.6} | {b:.6} |")?;
        let mut scores = Group {
            title,
            bars: vec![],
        };
        let mut counts = Group {
            title,
            bars: vec![],
        };
        for (label, fits) in ["Single", "Shared"].into_iter().zip(runs) {
            let f = &fits[i];
            scores.bars.push((label, f.score));
            counts.bars.push((label, f.hits() as f64));
            writeln!(
                table,
                "| {label} | {} | {:.6} | {} | {:.4} | {} / {} | {:.3} | {} |",
                f.seed,
                f.score,
                f.hits(),
                f.metrics.macro_f1,
                f.best_epoch,
                f.completed_epochs,
                f.elapsed_seconds,
                grouped(f.model_bytes)
            )?;
        }
        loss.push(scores);
        hits.push(counts);
    }
    let [single, shared] = &trials;
    writeln!(
        summary,
        "| Mean ↓ | **{:.6}** | {:.6} |\n| Std. dev. | {:.6} | {:.6} |",
        single.mean_score, shared.mean_score, single.stddev, shared.stddev
    )?;
    generated("design/member-grid-loss.md", &summary, write)?;
    generated("design/member-grid.md", &table, write)?;
    let view = runs.map(|fits| {
        fits.each_ref().map(|f| {
            json!({"seed":f.seed, "loss":f.score, "hits":f.hits(),
                "f1":f.metrics.macro_f1, "bytes":f.model_bytes})
        })
    });
    generated(
        "design/member-grid.json",
        &format!("{}\n", serde_json::to_string(&view)?),
        write,
    )?;
    let subtitle = "Car Evaluation · 288 validation rows";
    Ok(vec![
        (
            "member-grid-loss",
            panel("Log loss", subtitle, false, 5, &loss)?,
        ),
        (
            "member-grid-hits",
            scaled_panel("Correct grades", subtitle, true, 0, &hits, 288.)?,
        ),
    ])
}
