//! Keep both sessions separate. The figures show the repeat; the tables
//! retain every wall, scan and process peak median, including the control.
use super::{Group, generated, panel};
use crate::compare::quartiles::archived;
use anyhow::{Context, Result};
use std::{fmt::Write, path::Path};

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut table = String::from(
        "| Session | Training rows | Mode | Scan ms ↓ | Wall ms ↓ | Peak MiB ↓ | Spill bytes ↓ |\n| --- | ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = vec![];
    let mut peaks = vec![];
    let titles = [
        "1,048,576 · in memory",
        "1,048,577 · first spill",
        "8,388,609 · larger spill",
    ];
    for (session, cases) in ["First", "Repeat"].into_iter().zip(archived(dir)?) {
        for (title, case) in titles.into_iter().zip(cases) {
            let mut wall = Group {
                title,
                bars: vec![],
            };
            let mut ram = Group {
                title,
                bars: vec![],
            };
            for (label, mode, bytes) in [
                ("Standard", case.standard, 0),
                (
                    "Old robust",
                    case.previous.context("missing control")?,
                    case.spill_bytes,
                ),
                ("Robust", case.current, case.spill_bytes),
            ] {
                let peak = mode.peak_mib.context("missing preflight RAM")?;
                writeln!(
                    table,
                    "| {session} | {} | {label} | {:.2} | {:.2} | {peak:.2} | {bytes} |",
                    case.rows, mode.check_ms, mode.wall_ms
                )?;
                wall.bars.push((label, mode.wall_ms));
                ram.bars.push((label, peak));
            }
            if session == "Repeat" {
                times.push(wall);
                peaks.push(ram);
            }
        }
    }
    generated("design/quartiles.md", &table, write)?;
    let note = "Repeat · median of six fresh processes";
    Ok(vec![
        (
            "quartiles-time",
            panel("Wall time (ms)", note, false, 1, &times)?,
        ),
        (
            "quartiles-ram",
            panel("Peak RAM (MiB)", note, false, 2, &peaks)?,
        ),
    ])
}
