//! From the same checked predictions: pooled scores, five individual
//! weeks, seeding effects, process costs and the two clock boundaries.
mod backtest;

use super::{Group, generated, grouped, panel};
use crate::compare::paired::time_folds::{Report, Series, backtest::Study};
use anyhow::{Context, Result};
use serde_json::Value;
use std::fmt::Write;

fn groups(report: &Report, value: impl Fn(&Series) -> Result<f64>) -> Result<Vec<Group>> {
    report
        .series
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[expanding, rolling]| {
            Ok(Group {
                title: expanding.method,
                bars: vec![
                    ("Expanding", value(expanding)?),
                    ("Rolling", value(rolling)?),
                ],
            })
        })
        .collect()
}

fn tables(report: &Report, write: bool) -> Result<()> {
    let mut costs = String::from(
        "| Forecaster | History | Fit wall ↓ (s) | Peak RSS ↓ (MiB) | Model ↓ (bytes) |\n| --- | --- | ---: | ---: | ---: |\n",
    );
    let mut seeds = String::from(
        "| Forecaster | Seed | Expanding RMSE ↓ | Rolling RMSE ↓ | Change ↓ | Expanding MAE ↓ | Rolling MAE ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for [expanding, rolling] in report.series.as_chunks::<2>().0 {
        for (i, seed) in report.seeds.into_iter().enumerate() {
            let a = expanding.by_seed[i].pooled;
            let b = rolling.by_seed[i].pooled;
            writeln!(
                seeds,
                "| {} | {seed} | {:.4} | {:.4} | {:+.4} | {:.4} | {:.4} |",
                expanding.method,
                a.rmse,
                b.rmse,
                b.rmse - a.rmse,
                a.mae,
                b.mae
            )?;
        }
    }
    for s in &report.series {
        let peak = s.peak_rss_bytes.context("missing published fit peak")?;
        writeln!(
            costs,
            "| {} | {:?} | {:.6} | {:.4} | {} |",
            s.method,
            s.policy,
            s.wall_seconds,
            peak as f64 / 1_048_576.,
            grouped(s.model_bytes)
        )?;
    }
    generated("design/time-folds-costs.md", &costs, write)?;
    generated("design/time-folds-seeds.md", &seeds, write)?;
    let mut weeks = String::new();
    for metric in ["RMSE", "MAE"] {
        writeln!(
            weeks,
            "**{metric} ↓ (Wh)**\n\n| Forecaster | Pooled | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        )?;
        for (name, scores) in std::iter::once(("Last value".to_owned(), report.persistence)).chain(
            report
                .series
                .iter()
                .map(|s| (format!("{} · {:?}", s.method, s.policy), s.mean)),
        ) {
            write!(weeks, "| {name} |")?;
            for e in std::iter::once(scores.pooled).chain(scores.weeks) {
                let value = if metric == "RMSE" { e.rmse } else { e.mae };
                write!(weeks, " {value:.4} |")?;
            }
            writeln!(weeks)?;
        }
        weeks.push('\n');
    }
    weeks.pop();
    generated("design/time-folds-weeks.md", &weeks, write)
}

pub(super) fn figures(
    report: &Report,
    mut view: Value,
    commands: &Study,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    tables(report, write)?;
    view["scores"] = serde_json::to_value(report)?;
    generated("design/time-folds.json", &format!("{view}\n"), write)?;
    let mut rmse = groups(report, |s| Ok(s.mean.pooled.rmse))?;
    let mut mae = groups(report, |s| Ok(s.mean.pooled.mae))?;
    for (bars, v) in [
        (&mut rmse, report.persistence.pooled.rmse),
        (&mut mae, report.persistence.pooled.mae),
    ] {
        bars.push(Group {
            title: "Persistence",
            bars: vec![("Last value", v)],
        });
    }
    let time = groups(report, |s| Ok(s.wall_seconds))?;
    let ram = groups(report, |s| {
        Ok(s.peak_rss_bytes.context("missing published fit peak")? as f64 / 1_048_576.)
    })?;
    let quality = "5,040 readings · mean of three pooled scores";
    let mut charts = vec![
        (
            "time-folds-rmse",
            panel("RMSE (Wh)", quality, false, 2, &rmse)?,
        ),
        (
            "time-folds-mae",
            panel("MAE (Wh)", quality, false, 2, &mae)?,
        ),
        (
            "time-folds-wall",
            panel(
                "Fit wall (s)",
                "Median of 15 · timing differs by model",
                false,
                4,
                &time,
            )?,
        ),
        (
            "time-folds-ram",
            panel(
                "Peak RSS (MiB)",
                "Median of 15 · through model save",
                false,
                2,
                &ram,
            )?,
        ),
    ];
    charts.extend(backtest::figures(commands, write)?);
    Ok(charts)
}
