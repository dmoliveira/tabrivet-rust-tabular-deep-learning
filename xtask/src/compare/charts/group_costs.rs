//! Keep the repeated-input stress case on a separate scale from the short runs.
use super::{Group, generated, grouped, panel};
use crate::compare::group_costs;
use anyhow::{Context, Result};
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut table = String::from(
        "| Input | Rows | Overall ms ↓ | Grouped ms ↓ | Overall MiB ↓ | Grouped MiB ↓ | Δ ms | Δ MiB |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut control = String::from(
        "| Input | Wall ms ↓ | Peak MiB ↓ | Δ ms | Faster | Δ MiB |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let peak = |v: Option<f64>| v.context("missing group process peak");
    let mut figures = vec![];
    for s in group_costs::archived(data)? {
        let old = &s.control.previous;
        let a = &s.breakdown.previous;
        let b = &s.breakdown.current;
        writeln!(
            table,
            "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:+.3} | {:+.3} |",
            s.name,
            grouped(s.rows as u64),
            a.wall_ms,
            b.wall_ms,
            peak(a.peak_mib)?,
            peak(b.peak_mib)?,
            s.breakdown.paired_wall_ms,
            peak(s.breakdown.paired_peak_mib)?
        )?;
        writeln!(
            control,
            "| {} | {:.3} → {:.3} | {:.3} → {:.3} | {:+.3} | {}/6 | {:+.3} |",
            s.name,
            old.wall_ms,
            a.wall_ms,
            peak(old.peak_mib)?,
            peak(a.peak_mib)?,
            s.control.paired_wall_ms,
            s.control.wall_faster,
            peak(s.control.paired_peak_mib)?
        )?;
        if s.rows > 1_048_576 {
            for (name, metric, values) in [
                (
                    "groups-wall",
                    "Wall time (ms)",
                    [old.wall_ms, a.wall_ms, b.wall_ms],
                ),
                (
                    "groups-ram",
                    "Peak RAM (MiB)",
                    [peak(old.peak_mib)?, peak(a.peak_mib)?, peak(b.peak_mib)?],
                ),
            ] {
                let series = Group {
                    title: "1,054,464 rows · external sort",
                    bars: ["Prior CLI", "All rows", "By weekday"]
                        .into_iter()
                        .zip(values)
                        .collect(),
                };
                figures.push((
                    name,
                    panel(
                        metric,
                        "Bank × 128 · median of six runs",
                        false,
                        2,
                        &[series],
                    )?,
                ));
            }
        }
    }
    generated("design/group-costs.md", &table, write)?;
    generated("design/group-control.md", &control, write)?;
    Ok(figures)
}
