//! One three-network classifier and the same ordered validation visitors.
use super::{Study, list, panel, rounds, tables};
use crate::compare::paired::ensemble::class_speed;
use anyhow::{Context, Result};
use std::path::Path;

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = class_speed::verified(dir)?;
    let rows = list(&report["workloads"])?;
    let study = Study::Classes;
    tables(rows, study, write)?;
    let request = |route: &str, batch: u64| {
        rows.iter()
            .find(|w| {
                w["dataset"] == "msnbc"
                    && w["mode"] == "mean"
                    && w["route"] == route
                    && w["batch"] == batch
            })
            .context("missing MSNBC request")
    };
    let primary = request("row", 1)?;
    let mut warm = Vec::new();
    let mut tail = Vec::new();
    for route in ["row", "rows", "dense", "csr"] {
        let w = request(route, 1)?;
        let title = super::super::class_session::route(w)?;
        warm.push(study.group(title, w, "warm_ns", 0.001)?);
        tail.push(study.group(title, w, "p99_ns", 0.001)?);
    }
    let mut rates = Vec::new();
    let mut peaks = Vec::new();
    for (title, cap) in [("One reader", 1), ("Up to 32", 32), ("Up to 512", 512)] {
        let w = request("dense", cap)?;
        rates.push(study.group(title, w, "rows_per_second", 1.)?);
        peaks.push(study.group(title, w, "peak_mib", 1.)?);
    }
    let one = "MSNBC · Mean · top 3 · one reader";
    let dense = "MSNBC · Mean · top 3 · Dense";
    let direct = "MSNBC · Mean · top 3 · Direct 1";
    Ok(vec![
        (
            "class-speed-warm",
            panel("Warm call (µs)", one, false, 4, &warm)?,
        ),
        ("class-speed-tail", panel("p99 (µs)", one, false, 4, &tail)?),
        ("class-speed-rate", panel("Rows/s", dense, true, 1, &rates)?),
        (
            "class-speed-peak",
            panel("Peak RAM (MiB)", dense, false, 3, &peaks)?,
        ),
        (
            "class-speed-rounds",
            rounds(study, primary, "warm_ns", "Warm call (µs)", direct)?,
        ),
        (
            "class-speed-p99",
            rounds(study, primary, "p99_ns", "p99 (µs)", direct)?,
        ),
    ])
}
