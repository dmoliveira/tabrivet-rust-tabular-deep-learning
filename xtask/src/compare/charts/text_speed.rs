//! Show model load, resident text-to-CSR work and streaming exports separately.
use super::{Group, generated, grouped, panel};
use crate::compare::text_speed;
use anyhow::{Context, Result};
use std::{fmt::Write, path::Path};

const LABELS: [&str; 5] = [
    "6 examples · words",
    "6 examples · words + triples",
    "412 reviews · words",
    "412 reviews · words + triples",
    "67,257 headlines · words",
];

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let [first, final_run, batch] = text_speed::archived(data)?;
    let mut control = String::from(
        "| Input | Encode µs ↓ | Faster | Export ms ↓ | Faster | CLI peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut sdk = String::from(
        "| Input | Index bytes | Load µs ↓ | Encode µs ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut cli = String::from(
        "| Input | Export ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut paired = String::from(
        "| Input | Δ export ms | Faster exports | Δ wall ms | Faster processes | Δ peak MiB |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut initial = String::from(
        "| Input | Load µs ↓ | Encode µs ↓ | Export ms ↓ | CLI peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let peak = |v: Option<f64>| v.context("missing text process peak");
    for (title, result) in LABELS.into_iter().zip(batch) {
        let e = result.encode;
        let t = result.export;
        writeln!(
            control,
            "| {title} | {:.2} → {:.2} | {}/6 | {:.2} → {:.2} | {}/6 | {:.2} → {:.2} |",
            e.previous.operation_ms * 1000.,
            e.current.operation_ms * 1000.,
            e.faster,
            t.previous.operation_ms,
            t.current.operation_ms,
            t.faster,
            peak(t.previous.peak_mib)?,
            peak(t.current.peak_mib)?
        )?;
    }
    let mut times = Vec::new();
    let mut ram = Vec::new();
    for ((title, s), early) in LABELS.into_iter().zip(final_run).zip(first) {
        let (a, b) = (&s.encode.previous, &s.encode.current);
        writeln!(
            sdk,
            "| {title} | {} | {:.1} → {:.1} | {:.2} → {:.2} | {:.2} → {:.2} |",
            grouped(s.lookup_bytes as u64),
            s.load.previous.operation_ms * 1000.,
            s.load.current.operation_ms * 1000.,
            a.operation_ms * 1000.,
            b.operation_ms * 1000.,
            peak(a.peak_mib)?,
            peak(b.peak_mib)?
        )?;
        let t = &s.export;
        let (old, new) = (&t.previous, &t.current);
        writeln!(
            cli,
            "| {title} | {:.2} → {:.2} | {:.2} → {:.2} | {:.2} → {:.2} |",
            old.operation_ms,
            new.operation_ms,
            old.wall_ms,
            new.wall_ms,
            peak(old.peak_mib)?,
            peak(new.peak_mib)?
        )?;
        writeln!(
            paired,
            "| {title} | {:+.2} | {}/6 | {:+.2} | {}/6 | {:+.3} |",
            t.paired_ms,
            t.faster,
            t.paired_wall_ms,
            t.wall_faster,
            peak(t.paired_peak_mib)?
        )?;
        writeln!(
            initial,
            "| {title} | {:.1} → {:.1} | {:.2} → {:.2} | {:.2} → {:.2} | {:.2} → {:.2} |",
            early.load.previous.operation_ms * 1000.,
            early.load.current.operation_ms * 1000.,
            early.encode.previous.operation_ms * 1000.,
            early.encode.current.operation_ms * 1000.,
            early.export.previous.operation_ms,
            early.export.current.operation_ms,
            peak(early.export.previous.peak_mib)?,
            peak(early.export.current.peak_mib)?
        )?;
        if s.rows > 6 {
            let group = |x, y| Group {
                title,
                bars: vec![("Before", x), ("After", y)],
            };
            let per_row = 1000. / s.rows as f64;
            times.push(group(a.operation_ms * per_row, b.operation_ms * per_row));
            ram.push(group(peak(old.peak_mib)?, peak(new.peak_mib)?));
        }
    }
    generated("design/text-speed-sdk.md", &sdk, write)?;
    generated("design/text-speed-cli.md", &cli, write)?;
    generated("design/text-speed-pairs.md", &paired, write)?;
    generated("design/text-speed-index.md", &initial, write)?;
    generated("design/text-batch.md", &control, write)?;
    Ok(vec![
        (
            "text-encode",
            panel(
                "Encode (µs/row)",
                "Rust SDK · median of 6 runs",
                false,
                2,
                &times,
            )?,
        ),
        (
            "text-ram",
            panel(
                "Peak RAM (MiB)",
                "CSV export · median of 6 runs",
                false,
                2,
                &ram,
            )?,
        ),
    ])
}
