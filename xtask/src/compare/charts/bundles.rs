//! Pair whole-file and streamed storage on identical synthetic parameters.
use super::{Group, generated, grouped, panel};
use crate::compare::bundles;
use anyhow::{Context, Result};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let cases = bundles::summaries(data, true)?;
    let mut io = String::from(
        "| Model | Operation | Time ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: |\n",
    );
    let mut pairs = String::from(
        "| Model | Operation | Δ ms | Faster | Δ wall ms | Δ peak MiB | Lower peak |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut inspect = String::from(
        "| Model | File bytes | Inspect ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let peak = |v: Option<f64>| v.context("missing bundle process peak");
    let mut view = Vec::new();
    for case in &cases {
        let name = &case.name;
        view.push(json!({
            "name":name, "bytes":case.bytes, "parameters":case.parameters, "series":case.series,
        }));
        for (task, t) in [("Save", &case.save), ("Load", &case.load)] {
            let (a, b) = (&t.previous, &t.current);
            writeln!(
                io,
                "| {name} | {task} | {:.3} → {:.3} | {:.2} → {:.2} | {:.2} → {:.2} |",
                a.operation_ms,
                b.operation_ms,
                a.wall_ms,
                b.wall_ms,
                peak(a.peak_mib)?,
                peak(b.peak_mib)?
            )?;
            writeln!(
                pairs,
                "| {name} | {task} | {:+.4} | {}/6 | {:+.3} | {:+.3} | {}/6 |",
                t.paired_ms,
                t.faster,
                t.paired_wall_ms,
                peak(t.paired_peak_mib)?,
                t.lower_peak.context("missing paired peaks")?
            )?;
        }
        let i = &case.inspect.current;
        writeln!(
            inspect,
            "| {name} | {} | {:.3} | {:.2} | {:.2} |",
            grouped(case.bytes),
            i.operation_ms,
            i.wall_ms,
            peak(i.peak_mib)?
        )?;
    }
    generated("design/bundles-io.md", &io, write)?;
    generated("design/bundles-pairs.md", &pairs, write)?;
    generated("design/bundles-inspect.md", &inspect, write)?;
    generated(
        "design/bundles-view.json",
        &format!("{}\n", json!(view)),
        write,
    )?;

    let large = cases.last().context("missing 100,000 term model")?;
    let mut memory = Vec::new();
    let mut time = Vec::new();
    for (title, t) in [
        ("Save to disk", &large.save),
        ("Load for prediction", &large.load),
    ] {
        let group = |x, y| Group {
            title,
            bars: vec![("Before", x), ("After", y)],
        };
        memory.push(group(peak(t.previous.peak_mib)?, peak(t.current.peak_mib)?));
        time.push(group(t.previous.operation_ms, t.current.operation_ms));
    }
    let inspect_only = |v| Group {
        title: "Check the file without loading a predictor",
        bars: vec![("CLI", v)],
    };
    memory.push(inspect_only(peak(large.inspect.current.peak_mib)?));
    time.push(inspect_only(large.inspect.current.operation_ms));
    let caption = "100,000 words · ReLU 256 · median of 6 runs";
    Ok(vec![
        (
            "bundles-ram",
            panel("Peak RAM (MiB)", caption, false, 2, &memory)?,
        ),
        (
            "bundles-time",
            panel("Operation (ms)", caption, false, 2, &time)?,
        ),
    ])
}
