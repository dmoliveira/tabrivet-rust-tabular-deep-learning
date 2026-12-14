//! Compare two transforms at a fixed loss and seed. The tree reference sees
//! the same raw labels and encoded inputs in either comparison.
use super::{Group, generated, panel, robust::summarize};
use crate::compare::robust::{Case, Fit, Summary, average, matched_scales, peak};
use anyhow::{Context, Result};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let [scaled, fixed] = matched_scales(dir)?;
    let mut figures = study(&scaled, false, write)?;
    figures.extend(study(&fixed, true, write)?);
    let score = |fits: &[Fit; 3]| {
        json!({
            "mean":average(fits, |f| f.summary.rmse),
            "seeds":fits.each_ref().map(|f| f.summary.rmse)
        })
    };
    let mut explorer = vec![];
    for (a, b) in scaled
        .as_chunks::<2>()
        .0
        .iter()
        .zip(fixed.as_chunks::<2>().0)
    {
        let mut modes = vec![];
        for (s, f) in a.iter().zip(b) {
            // Scaled study: MSE + 3 deltas. Fixed study: skip repeated MSE.
            let scores = s.fits[..12]
                .as_chunks::<3>()
                .0
                .iter()
                .chain(f.fits[3..12].as_chunks::<3>().0)
                .map(score)
                .collect::<Vec<_>>();
            modes.push(json!({"center":s.center, "divisor":s.divisor, "scores":scores}));
        }
        let (name, unit) = if a[0].dataset == "mpg" {
            ("Auto MPG", "mpg")
        } else {
            ("Abalone", "rings")
        };
        explorer.push(json!({
            "name":name, "unit":unit, "changed":a[0].changed, "modes":modes,
            "trees":score(a[0].fits[12..].try_into()?),
        }));
    }
    let seeds = scaled[0].fits[..3]
        .iter()
        .map(|f| f.seed)
        .collect::<Vec<_>>();
    let data = json!({"cases":explorer, "seeds":seeds});
    generated("design/scaling.json", &format!("{data}\n"), write)?;
    Ok(figures)
}

fn study(cases: &[Case], fixed: bool, write: bool) -> Result<Vec<(&'static str, String)>> {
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
    for (i, pair) in cases.as_chunks::<2>().0.iter().enumerate() {
        let name = ["Auto MPG", "Abalone"][i / 2];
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
        let mut errors = if fixed {
            [
                "Squared error",
                "Huber · cutoff 0.5",
                "Huber · cutoff 1",
                "Huber · cutoff 2",
                "Tree reference",
            ]
        } else {
            [
                "Squared error",
                "Huber δ 0.25",
                "Huber δ 0.5",
                "Huber δ 1",
                "Tree reference",
            ]
        }
        .map(group);
        let mut time = group(title);
        let mut ram = group(title);
        for (case, mode) in pair.iter().zip(["Standard", "Robust"]) {
            let sec = case.grid_wall_seconds;
            let mib = case.grid_peak_bytes.context("missing grid peak")? as f64 / 1_048_576.;
            time.bars.push((mode, sec));
            ram.bars.push((mode, mib));
            for (j, fits) in case.fits.as_chunks::<3>().0.iter().enumerate() {
                let Summary {
                    rmse,
                    mae,
                    r2,
                    latency_us: [p50, p95, p99],
                    rows_per_second: rate,
                } = summarize(fits);
                let method = fits[0].method.as_str();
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
                if method == "XGBoost" {
                    errors[j].bars.push(("XGBoost", rmse));
                } else {
                    errors[j].bars.push((mode, rmse));
                    if j == case.selected {
                        writeln!(
                            grids,
                            "| {title} | {mode} | {method} | {rmse:.4} | {sec:.2} | {mib:.2} |"
                        )?;
                    }
                }
            }
        }
        if pair[0].changed > 0 {
            let (id, metric, scope) = if i == 1 {
                (
                    if fixed { "cutoffs-mpg" } else { "scaling-mpg" },
                    "RMSE (mpg)",
                    "14 altered labels · 58 validation cars",
                )
            } else {
                (
                    if fixed {
                        "cutoffs-rings"
                    } else {
                        "scaling-rings"
                    },
                    "RMSE (rings)",
                    "122 altered labels · 453 validation shells",
                )
            };
            figures.push((id, panel(metric, scope, false, 3, &errors)?));
        }
        times.push(time);
        peaks.push(ram);
    }
    let scope = "One fresh process · 12 neural fits per grid";
    figures.push((
        if fixed {
            "cutoffs-time"
        } else {
            "scaling-time"
        },
        panel("Grid time (s)", scope, false, 2, &times)?,
    ));
    figures.push((
        if fixed { "cutoffs-ram" } else { "scaling-ram" },
        panel("Peak RAM (MiB)", scope, false, 2, &peaks)?,
    ));
    let prefix = if fixed { "cutoffs" } else { "scaling" };
    generated(&format!("design/{prefix}-grids.md"), &grids, write)?;
    generated(&format!("design/{prefix}-scores.md"), &scores, write)?;
    generated(&format!("design/{prefix}-response.md"), &resources, write)?;
    Ok(figures)
}
