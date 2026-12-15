//! Use the same validated pairs for the tables, figures and round selector.
use super::{Group, generated, grouped, panel};
use crate::compare::{group_costs::speed::csv, trials::metric};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut costs = String::from(
        "| Input | Task | Rows | Wall ms ↓ | Paired Δ ms | Faster | Rows/s ↑ | Peak MiB ↓ | Paired Δ MiB |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut scans = String::from(
        "| Input | Scan ms ↓ | Paired Δ ms | Faster | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut wall = vec![];
    let mut memory = vec![];
    let mut examples = vec![];
    let peak = |x: Option<f64>| x.context("missing published CSV peak");
    for row in csv::archived(data)? {
        let p = &row.pair;
        let (a, b) = (&p.previous, &p.current);
        let ms = format!("{:.3} → {:.3}", a.wall_ms, b.wall_ms);
        let ram = format!("{:.3} → {:.3}", peak(a.peak_mib)?, peak(b.peak_mib)?);
        let rate = |ms: f64| grouped((1000. * row.rows as f64 / ms).round() as u64);
        writeln!(
            costs,
            "| {} | {} | {} | {ms} | {:+.3} | {}/6 | {} → {} | {ram} | {:+.3} |",
            row.name,
            row.task,
            grouped(row.rows as u64),
            p.paired_wall_ms,
            p.wall_faster,
            rate(a.wall_ms),
            rate(b.wall_ms),
            peak(p.paired_peak_mib)?
        )?;
        if row.task == "Scan" {
            writeln!(
                scans,
                "| {} | {:.3} → {:.3} | {:+.3} | {}/6 | {ms} | {ram} |",
                row.name, a.operation_ms, b.operation_ms, p.paired_ms, p.faster
            )?;
            let group = |before, after| Group {
                title: row.name,
                bars: vec![("Before", before), ("Reuse", after)],
            };
            wall.push(group(a.wall_ms, b.wall_ms));
            memory.push(group(peak(a.peak_mib)?, peak(b.peak_mib)?));
        }
        let pairs = row.series()?;
        examples.push(json!({
            "name": format!("{} · {}", row.name, row.task),
            "rows": row.rows,
            "primary": row.primary(),
            "wall_ms": metric(pairs.map(|[a, b, _, _]| [a, b]), false),
            "peak_mib": metric(pairs.map(|[_, _, a, b]| [a, b]), false),
        }));
    }
    ensure!(examples.iter().filter(|v| v["primary"] == true).count() == 1);
    generated("design/csv-costs.md", &costs, write)?;
    generated("design/csv-scans.md", &scans, write)?;
    generated(
        "design/csv-costs.json",
        &format!("{}\n", json!(examples)),
        write,
    )?;
    let what = "Describe · training and validation CSVs";
    Ok(vec![
        ("csv-time", panel("Wall time (ms)", what, false, 3, &wall)?),
        (
            "csv-peak",
            panel("Peak RAM (MiB)", what, false, 3, &memory)?,
        ),
    ])
}
