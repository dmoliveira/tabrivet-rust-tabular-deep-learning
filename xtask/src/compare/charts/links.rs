//! Publish the validation-only link sweep, including the cases where a
//! smaller graph reaches more areas or recovers a different hidden visit.
use super::{Group, generated, panel};
use crate::compare::links::{SLOTS, results};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut rows = results(dir, true)?;
    let mut titles = Vec::new();
    for row in csv::Reader::from_path("examples/msweb/areas.csv")?.deserialize() {
        let (id, _, name, _): (usize, u16, String, String) = row?;
        ensure!(id == titles.len(), "site areas out of order");
        titles.push(name);
    }
    let mut storage = Vec::new();
    let mut search = Vec::new();
    let mut scores = String::from(
        "| Links per area | Hits ↑ | Gained | Lost | NDCG ↑ | Areas shown | Short lists ↓ |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = String::from(
        "| Limit | Edges | CSR bytes ↓ | Build ms ↓ | Search ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (row, label) in rows.iter_mut().zip([
        "1 link",
        "5 links",
        "10 links",
        "20 links",
        "50 links",
        "100 links",
        "All links",
    ]) {
        let limit = row.neighbors;
        let ten = row.at.last().context("missing top ten")?;
        writeln!(
            scores,
            "| {limit} | {} | {} | {} | {:.5} | {} | {} |",
            ten.hits, ten.gained, ten.lost, ten.ndcg, ten.areas, ten.short
        )?;
        writeln!(
            times,
            "| {limit} | {} | {} | {:.3} | {:.3} | {:.3} | {:.2} |",
            row.edges,
            row.bytes,
            row.build_ms,
            row.retrieve_ms,
            row.wall_ms,
            row.peak_mib.context("incomplete peak measurements")?
        )?;
        storage.push((label, row.bytes as f64 / 1024.));
        search.push((label, row.retrieve_ms));
        // Use the actual top results for the first validation visitor.
        for hit in row.example["suggestions"]
            .as_array_mut()
            .context("missing first list")?
        {
            let id = hit["area"].as_u64().context("missing area")? as usize;
            hit["title"] = json!(titles.get(id).context("area not in catalog")?);
        }
    }
    generated("design/peer-link-scores.md", &scores, write)?;
    generated("design/peer-link-times.md", &times, write)?;
    let data = json!({"slots": SLOTS, "rows": rows});
    generated("design/peer-links.json", &format!("{data}\n"), write)?;
    let plot = |title, subtitle, digits, bars| {
        panel(
            title,
            subtitle,
            false,
            digits,
            &[Group {
                title: "Maximum outgoing links per area",
                bars,
            }],
        )
    };
    Ok(vec![
        (
            "peer-link-storage",
            plot(
                "Graph size",
                "KiB · CSR entries and row offsets",
                2,
                storage,
            )?,
        ),
        (
            "peer-link-search",
            plot(
                "Search time",
                "ms · up to ten results for 3,398 visitors",
                3,
                search,
            )?,
        ),
    ])
}
