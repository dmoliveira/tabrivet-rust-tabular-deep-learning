//! Pair like-for-like reports. The early three comparisons isolate changes;
//! the confirmation uses the same executable for both report types.
use super::{Group, generated, panel};
use crate::compare::{group_costs::speed, trials::Comparison};
use anyhow::{Context, Result};
use std::{fmt::Write, path::Path};

fn peak(v: Option<f64>) -> Result<f64> {
    v.context("missing peak RAM in published report trials")
}

fn row(table: &mut String, input: &str, mode: &str, pair: &Comparison) -> Result<()> {
    let (a, b) = (&pair.previous, &pair.current);
    writeln!(
        table,
        "| {input} | {mode} | {:.3} → {:.3} | {:+.3} | {}/6 | {:.3} → {:.3} | {:+.3} |",
        a.wall_ms,
        b.wall_ms,
        pair.paired_wall_ms,
        pair.wall_faster,
        peak(a.peak_mib)?,
        peak(b.peak_mib)?,
        peak(pair.paired_peak_mib)?,
    )?;
    Ok(())
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let all = speed::published(data)?;
    let [(_, primary), stages @ ..] = all.pairs;
    let header = "| Input | Report | Wall ms ↓ | Δ ms | Faster | Peak MiB ↓ | Δ MiB |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n";
    let mut table = String::from(header);
    let mut wall = Vec::new();
    let mut ram = Vec::new();
    for s in primary {
        for (mode, pair) in [("Overall", s.overall), ("Grouped", s.grouped)] {
            row(&mut table, s.name, mode, &pair)?;
            let title = match (s.name, mode) {
                ("Bank × 128", "Overall") => "One file · overall",
                ("Bank × 128", _) => "One file · grouped",
                ("Bank × 127", "Overall") => "In memory · overall",
                ("Bank × 127", _) => "In memory · grouped",
                _ => continue,
            };
            let group = |a, b| Group {
                title,
                bars: vec![("Before", a), ("After", b)],
            };
            wall.push(group(pair.previous.wall_ms, pair.current.wall_ms));
            ram.push(group(
                peak(pair.previous.peak_mib)?,
                peak(pair.current.peak_mib)?,
            ));
        }
    }
    generated("design/report-speed.md", &table, write)?;
    let mut history = String::from(header);
    for s in all.history {
        row(&mut history, s.name, "Overall", &s.control)?;
    }
    generated("design/report-history.md", &history, write)?;
    let mut steps = String::from(
        "| Change | Input | Overall Δ ms | Faster | Δ MiB | Grouped Δ ms | Faster | Δ MiB |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (change, runs) in stages {
        for s in runs.into_iter().filter(|s| s.rows > 1_000_000) {
            write!(steps, "| {change} | {} |", s.name)?;
            for pair in [s.overall, s.grouped] {
                write!(
                    steps,
                    " {:+.3} | {}/6 | {:+.3} |",
                    pair.paired_wall_ms,
                    pair.wall_faster,
                    peak(pair.paired_peak_mib)?
                )?;
            }
            steps.push('\n');
        }
    }
    generated("design/report-stages.md", &steps, write)?;
    let scope = "Bank × 128 and × 127 · six pairs each";
    Ok(vec![
        (
            "report-time",
            panel("Wall time (ms)", scope, false, 2, &wall)?,
        ),
        (
            "report-ram",
            panel("Peak RAM (MiB)", scope, false, 2, &ram)?,
        ),
    ])
}
