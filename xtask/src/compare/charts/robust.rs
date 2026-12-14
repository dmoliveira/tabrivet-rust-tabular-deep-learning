//! Derive the tables, interactive controls and charts from the same fits.
use super::{Group, generated, panel};
use crate::compare::{
    report::median,
    robust::{Fit, LOSSES, NAMES, Summary, average, peak, verify},
};
use anyhow::{Context, Result};
use serde_json::json;
use std::{fmt::Write, path::Path};

// Average validation scores; take medians of independent process timings.
pub(super) fn summarize(fits: &[Fit; 3]) -> Summary {
    Summary {
        rmse: average(fits, |f| f.summary.rmse),
        mae: average(fits, |f| f.summary.mae),
        r2: average(fits, |f| f.summary.r2),
        latency_us: [0, 1, 2]
            .map(|k| median(&mut fits.each_ref().map(|f| f.summary.latency_us[k]))),
        rows_per_second: median(&mut fits.each_ref().map(|f| f.summary.rows_per_second)),
    }
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut scores = String::from(
        "| Table | Labels | Model | RMSE ↓ | MAE ↓ | R² ↑ | Epoch or round · 42 / 7 / 123 |\n| --- | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut resources = String::from(
        "| Table | Labels | Model | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Rows/s ↑ | Peak MiB ↓ |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut grids = String::from(
        "| Table | Labels | Best loss | Seconds ↓ | Peak MiB ↓ |\n| --- | --- | --- | ---: | ---: |\n",
    );
    let mut errors = vec![];
    let mut tail = vec![];
    let mut peaks = vec![];
    let mut explorer = vec![];
    for (i, case) in verify(dir, true, &LOSSES)?.into_iter().enumerate() {
        let name = ["Auto MPG", "Abalone"][i / 2];
        let unit = ["mpg", "rings"][i / 2];
        let labels = ["Original", "Altered"][i % 2];
        let title = [
            "Auto MPG · original",
            "Auto MPG · 14 altered",
            "Abalone · original",
            "Abalone · 122 altered",
        ][i];
        let selected = NAMES[case.selected];
        let grid_peak = case.grid_peak_bytes.context("grid RSS")? as f64 / 1_048_576.;
        writeln!(
            grids,
            "| {name} | {labels} | {selected} | {:.2} | {grid_peak:.2} |",
            case.grid_wall_seconds
        )?;
        let mut quality = Group {
            title,
            bars: vec![],
        };
        let mut times = Group {
            title,
            bars: vec![],
        };
        let mut ram = Group {
            title,
            bars: vec![],
        };
        let mut methods = vec![];
        for (method, fits) in NAMES.into_iter().zip(case.fits.as_chunks::<3>().0) {
            let Summary {
                rmse,
                mae,
                r2,
                latency_us: [p50, p95, p99],
                rows_per_second: rate,
            } = summarize(fits);
            let [a, b, c] = fits.each_ref().map(|f| f.epoch_or_round);
            let mib = peak(fits).context("response RSS")?;
            writeln!(
                scores,
                "| {name} | {labels} | {method} | {rmse:.4} | {mae:.4} | {r2:.4} | {a} / {b} / {c} |"
            )?;
            writeln!(
                resources,
                "| {name} | {labels} | {method} | {p50:.3} | {p95:.3} | {p99:.3} | {rate:.0} | {mib:.2} |"
            )?;
            quality.bars.push((method, rmse));
            if method == selected || method == "XGBoost" {
                times.bars.push((method, p99));
                ram.bars.push((method, mib));
            }
            let rows = fits.each_ref().map(|f| {
                let s = &f.summary;
                json!({"seed":f.seed,"rmse":s.rmse,"mae":s.mae,"p50":s.latency_us[0],
                    "p95":s.latency_us[1],"p99":s.latency_us[2],"rate":s.rows_per_second,
                    "mib": f.peak_bytes.map(|b| b as f64 / 1_048_576.)})
            });
            methods.push(json!({
                "label":method,"rows":rows,
                "summary":{"rmse":rmse,"mae":mae,"p50":p50,"p95":p95,"p99":p99,"rate":rate,"mib":mib}
            }));
        }
        errors.push(quality);
        tail.push(times);
        peaks.push(ram);
        explorer.push(
            json!({"name":name,"labels":labels,"changed":case.changed,"std":case.divisor,
            "unit":unit,"selected":selected,"methods":methods}),
        );
    }
    generated("design/robust-scores.md", &scores, write)?;
    generated("design/robust-response.md", &resources, write)?;
    generated("design/robust-grids.md", &grids, write)?;
    generated(
        "design/robust.json",
        &format!("{}\n", json!(explorer)),
        write,
    )?;
    let scope = "One row · median of three processes";
    Ok(vec![
        (
            "robust-mpg",
            panel(
                "RMSE (mpg)",
                "58 validation cars · mean of three seeds",
                false,
                3,
                &errors[..2],
            )?,
        ),
        (
            "robust-rings",
            panel(
                "RMSE (rings)",
                "453 validation shells · mean of three seeds",
                false,
                3,
                &errors[2..],
            )?,
        ),
        (
            "robust-p99",
            panel("p99 latency (µs)", scope, false, 3, &tail)?,
        ),
        (
            "robust-ram",
            panel("Peak RAM (MiB)", scope, false, 2, &peaks)?,
        ),
    ])
}
