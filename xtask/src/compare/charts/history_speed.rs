//! Separate process pairs for the first index and the compact follow-up.
use super::{Group, generated, grouped, panel};
use crate::compare::{history_speed, trials::Metric};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

fn medians(m: &Metric) -> String {
    format!("{:.3} → {:.3}", m.previous, m.current)
}

fn comparison(m: &Metric) -> String {
    format!("{} | {:+.3} · {}/6", medians(m), m.paired_delta, m.wins)
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (first, packed) = history_speed::published(data)?;
    let mut costs = String::from(
        "| Products · Job · History | Prepare ms ↓ | Δ · lower | Wall ms ↓ | Δ · lower | Peak MiB ↓ | Δ · lower |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut stages = String::from(
        "| Products · Job · History | Build ms ↓ | Snapshots ms ↓ | Labels ms ↓ |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut flags = String::from(
        "| Products · Job · History | First Δ MiB ↓ | Follow-up Δ MiB ↓ |\n| --- | ---: | ---: |\n",
    );
    let mut records = vec![];
    let mut times = vec![];
    let mut peaks = vec![];
    for (before, row) in first.iter().zip(&packed) {
        let c = row.case;
        let name = format!(
            "{} · {} · {}",
            grouped(c.products() as u64),
            c.name,
            c.rule()
        );
        let peak = row.peak.as_ref().context("missing published history RSS")?;
        writeln!(
            costs,
            "| {name} | {} | {} | {} |",
            comparison(&row.preparation),
            comparison(&row.wall),
            comparison(peak)
        )?;
        writeln!(
            stages,
            "| {name} | {} | {} | {} |",
            medians(&row.build),
            medians(&row.snapshot),
            row.labels.as_ref().map_or_else(|| "—".into(), medians)
        )?;
        if before.flagged() {
            let old = before.peak.as_ref().context("missing first RSS")?;
            writeln!(
                flags,
                "| {name} | {:+.3} | {:+.3} |",
                old.paired_delta, peak.paired_delta
            )?;
        }
        records.push(json!({
            "name":name, "rows":row.rows, "primary":c.primary(),
            "prepare_ms":row.preparation, "wall_ms":row.wall, "peak_mib":peak,
            "build_ms":row.build, "snapshot_ms":row.snapshot, "label_ms":row.labels,
        }));
        if c.products() == 2877 && !c.decay {
            let group = |m: &Metric| Group {
                title: c.name,
                bars: vec![("Before", m.previous), ("Packed", m.current)],
            };
            times.push(group(&row.preparation));
            peaks.push(group(peak));
        }
    }
    ensure!(records.len() == 20 && times.len() == 5);
    generated("design/history-costs.md", &costs, write)?;
    generated("design/history-stages.md", &stages, write)?;
    generated("design/history-flags.md", &flags, write)?;
    generated(
        "design/history-costs.json",
        &format!("{}\n", json!(records)),
        write,
    )?;
    let subtitle = "2,877 products · Count · six pairs per job";
    Ok(vec![
        (
            "history-time",
            panel("Preparation (ms)", subtitle, false, 3, &times)?,
        ),
        (
            "history-peak",
            panel("Peak RAM (MiB)", subtitle, false, 3, &peaks)?,
        ),
    ])
}
