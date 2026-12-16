//! The one-time save belongs in the crossover estimate, not in either
//! 64-query job. Pair both search jobs within each measured round.
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::story_search::index;
use anyhow::{Context, Result};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = index::replay(dir)?;
    let mut sizes = String::from(
        "| Catalog | Logical bytes ↓ | File bytes ↓ | Save ms ↓ | Saved per batch ms ↑ | First cheaper batch |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Catalog | Measure ↓ | Save | Rebuild | Reopen | Paired Δ | Reopen lower |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let names = [
        "June · TF-IDF",
        "June · BM25",
        "July–August · TF-IDF",
        "July–August · BM25",
    ];
    let (mut wall, mut peak, mut viewer) = (vec![], vec![], vec![]);
    for (title, case) in names.into_iter().zip(list(&report["cases"])?) {
        let jobs = &case["costs"];
        let paired = &case["paired"];
        let save = number(&jobs["save"]["wall_ms"])?;
        let gain = -number(&paired["wall_ms"]["paired_delta"])?;
        let batches = case["crossover_requests"]
            .as_u64()
            .map_or_else(|| "—".to_owned(), |n| n.to_string());
        writeln!(
            sizes,
            "| {title} | {} | {} | {save:.3} | {gain:.3} | {batches} |",
            grouped(case["index_bytes"].as_u64().context("logical bytes")?),
            grouped(case["artifact_bytes"].as_u64().context("file bytes")?)
        )?;
        for (key, label, digits) in [
            ("wall_ms", "Wall ms", 3),
            ("operation_ms", "Operation ms", 3),
            ("peak_bytes", "Peak bytes", 0),
            ("peak_mib", "Peak MiB", 3),
        ] {
            let metric = &paired[key];
            let a = number(&jobs["save"][key])?;
            let b = number(&metric["previous"])?;
            let c = number(&metric["current"])?;
            writeln!(
                costs,
                "| {title} | {label} | {a:.digits$} | {b:.digits$} | {c:.digits$} | {:+.digits$} | {}/6 |",
                number(&metric["paired_delta"])?,
                metric["wins"]
            )?;
            if matches!(key, "wall_ms" | "peak_mib") {
                let chart = if key == "wall_ms" {
                    &mut wall
                } else {
                    &mut peak
                };
                chart.push(Group {
                    title,
                    bars: vec![("Save once", a), ("Rebuild", b), ("Reopen", c)],
                });
            }
        }
        let saves = list(&case["observations"])?
            .iter()
            .filter(|o| o["job"] == "save" && o["round"] != 0)
            .map(|o| Ok(1000. * number(&o["process"]["wall_seconds"])?))
            .collect::<Result<Vec<_>>>()?;
        viewer.push(json!({"name":title,"titles":case["catalog"]["rows"],
            "primary":case["split"]=="test" && case["method"]=="bm25",
            "save":save,"gain":gain,"saves":saves,"pairs":paired["wall_ms"]["pairs"]}));
    }
    generated("design/story-index-sizes.md", &sizes, write)?;
    generated("design/story-index-costs.md", &costs, write)?;
    generated(
        "design/story-index.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let scope = "One save or one batch of 64 queries · medians";
    Ok(vec![
        (
            "saved-search-wall",
            panel("Wall time (ms)", scope, false, 2, &wall)?,
        ),
        (
            "saved-search-peak",
            panel("Peak RAM (MiB)", scope, false, 3, &peak)?,
        ),
    ])
}
