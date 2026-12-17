//! One five-week invocation per seed. Never mix these clocks with
//! the separate single-fit measurements in the original comparison.
use super::{Group, generated, grouped, panel};
use crate::compare::paired::time_folds::backtest::{Study, Summary};
use anyhow::{Context, Result, ensure};
use std::fmt::Write;

fn pair(
    title: &'static str,
    [a, b]: &[Summary; 2],
    get: impl Fn(&Summary) -> Result<f64>,
) -> Result<Group> {
    Ok(Group {
        title,
        bars: vec![("Expanding", get(a)?), ("Rolling", get(b)?)],
    })
}

pub(super) fn figures(study: &Study, write: bool) -> Result<[(&'static str, String); 2]> {
    ensure!(study.guarded, "unguarded published backtest");
    let histories: &[Summary; 2] = study.histories.as_slice().try_into()?;
    let mut costs = String::from(
        "| History | Wall ↓ (s) | Exit peak ↓ (MiB) | Timer ↓ (s) | Pre-report peak ↓ (MiB) |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut seeds = String::from(
        "| History | Seed | RMSE ↓ (Wh) | MAE ↓ (Wh) | R² ↑ | Export (bytes) |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut disk = String::from(
        "| History | Temporary CSV (bytes) | 15 saved splits (bytes) |\n| --- | ---: | ---: |\n",
    );
    let peak = |h: &Summary| h.cost.peak_rss_mib.context("missing published exit peak");
    let internal = |h: &Summary| {
        h.cost
            .pre_report_peak_mib
            .context("missing pre-report peak")
    };
    for h in histories {
        writeln!(
            costs,
            "| {:?} | {:.6} | {:.5} | {:.6} | {:.5} |",
            h.policy,
            h.cost.wall_seconds,
            peak(h)?,
            h.cost.elapsed_seconds,
            internal(h)?
        )?;
        writeln!(
            disk,
            "| {:?} | {} | {} |",
            h.policy,
            grouped(h.snapshot_bytes as u64),
            grouped(h.split_bytes as u64)
        )?;
        for s in &h.seeds {
            let (a, b) = (s.pooled, s.equal_fold);
            writeln!(
                seeds,
                "| {:?} | {} | {:.4} / {:.4} | {:.4} / {:.4} | {:.4} / {:.4} | {} |",
                h.policy,
                s.seed,
                a.rmse,
                b.rmse,
                a.mae,
                b.mae,
                a.r2,
                b.r2,
                grouped(s.export_bytes as u64)
            )?;
        }
    }
    generated("design/backtest-costs.md", &costs, write)?;
    generated("design/backtest-disk.md", &disk, write)?;
    generated("design/backtest-seeds.md", &seeds, write)?;
    generated(
        "design/backtest.json",
        &format!("{}\n", serde_json::to_string(study)?),
        write,
    )?;
    let time = [
        pair("Whole process", histories, |h| Ok(h.cost.wall_seconds))?,
        pair("Snapshot through export", histories, |h| {
            Ok(h.cost.elapsed_seconds)
        })?,
    ];
    let ram = [
        pair("Through exit", histories, peak)?,
        pair("Before writing the report", histories, internal)?,
    ];
    let note = "Five weekly fits · median of three commands";
    Ok([
        ("backtest-wall", panel("Time (s)", note, false, 4, &time)?),
        (
            "backtest-ram",
            panel("Peak RSS (MiB)", note, false, 3, &ram)?,
        ),
    ])
}
