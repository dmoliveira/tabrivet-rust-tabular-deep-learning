//! Compare two transforms at a fixed loss and seed. The tree reference sees
//! the same raw labels and encoded inputs in either comparison.
use super::{Group, generated, panel, robust::summarize};
use crate::compare::robust::{NAMES, SCALING, Summary, peak, verify};
use anyhow::{Context, Result};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let cases = verify(dir, true, &SCALING)?;
    let mut scores = String::from(
        "| Table | Labels | Scale | Loss | RMSE ↓ | MAE ↓ | R² ↑ |\n| --- | --- | --- | --- | ---: | ---: | ---: |\n",
    );
    let mut resources = String::from(
        "| Table | Scale | Loss | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Rows/s ↑ | Peak MiB ↓ |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut grids = String::from(
        "| Table | Scale | Best loss | RMSE ↓ | Seconds ↓ | Peak MiB ↓ |\n| --- | --- | --- | ---: | ---: | ---: |\n",
    );
    let mut figures = vec![];
    let mut times = vec![];
    let mut peaks = vec![];
    let mut explorer = vec![];
    for (i, pair) in cases.as_chunks::<2>().0.iter().enumerate() {
        let name = ["Auto MPG", "Abalone"][i / 2];
        let unit = ["mpg", "rings"][i / 2];
        let labels = ["Original", "Altered"][i % 2];
        let title = [
            "Auto MPG · original",
            "Auto MPG · 14 altered",
            "Abalone · original",
            "Abalone · 122 altered",
        ][i];
        let group = |title| Group {
            title,
            bars: vec![],
        };
        let mut errors = [
            "Squared error",
            "Huber δ 0.25",
            "Huber δ 0.5",
            "Huber δ 1",
            "Tree reference",
        ]
        .map(group);
        let mut time = group(title);
        let mut ram = group(title);
        let mut modes = vec![];
        let mut trees = None;
        for (case, mode) in pair.iter().zip(["Standard", "Robust"]) {
            let sec = case.grid_wall_seconds;
            let mib = case.grid_peak_bytes.context("missing grid peak")? as f64 / 1_048_576.;
            time.bars.push((mode, sec));
            ram.bars.push((mode, mib));
            let mut methods = vec![];
            for (j, fits) in case.fits.as_chunks::<3>().0.iter().enumerate() {
                let Summary {
                    rmse,
                    mae,
                    r2,
                    latency_us: [p50, p95, p99],
                    rows_per_second: rate,
                } = summarize(fits);
                let method = NAMES[j];
                let inference = peak(fits).context("missing inference RAM")?;
                let scale = if method == "XGBoost" { "Raw" } else { mode };
                writeln!(
                    scores,
                    "| {name} | {labels} | {scale} | {method} | {rmse:.6} | {mae:.4} | {r2:.4} |"
                )?;
                writeln!(
                    resources,
                    "| {title} | {scale} | {method} | {p50:.3} | {p95:.3} | {p99:.3} | {rate:.0} | {inference:.2} |"
                )?;
                let row = json!({"mean":rmse, "seeds":fits.each_ref().map(|f| f.summary.rmse)});
                if method == "XGBoost" {
                    errors[j].bars.push((method, rmse));
                    trees = Some(row);
                } else {
                    errors[j].bars.push((mode, rmse));
                    methods.push(row);
                    if j == case.selected {
                        writeln!(
                            grids,
                            "| {title} | {mode} | {method} | {rmse:.4} | {sec:.2} | {mib:.2} |"
                        )?;
                    }
                }
            }
            modes.push(json!({"center":case.center, "divisor":case.divisor, "scores":methods}));
        }
        if pair[0].changed > 0 {
            let (id, metric, scope) = if i == 1 {
                (
                    "scaling-mpg",
                    "RMSE (mpg)",
                    "14 altered labels · 58 validation cars",
                )
            } else {
                (
                    "scaling-rings",
                    "RMSE (rings)",
                    "122 altered labels · 453 validation shells",
                )
            };
            figures.push((id, panel(metric, scope, false, 3, &errors)?));
        }
        times.push(time);
        peaks.push(ram);
        explorer.push(json!({
            "name":name, "unit":unit, "changed":pair[0].changed, "modes":modes,
            "trees":trees.context("missing reference")?,
        }));
    }
    let scope = "One fresh process · 12 neural fits per grid";
    figures.push((
        "scaling-time",
        panel("Grid time (s)", scope, false, 2, &times)?,
    ));
    figures.push((
        "scaling-ram",
        panel("Peak RAM (MiB)", scope, false, 2, &peaks)?,
    ));
    generated("design/scaling-grids.md", &grids, write)?;
    generated("design/scaling-scores.md", &scores, write)?;
    generated("design/scaling-response.md", &resources, write)?;
    let seeds = cases[0].fits[..3]
        .iter()
        .map(|f| f.seed)
        .collect::<Vec<_>>();
    let data = json!({"cases":explorer, "seeds":seeds});
    generated("design/scaling.json", &format!("{data}\n"), write)?;
    Ok(figures)
}
