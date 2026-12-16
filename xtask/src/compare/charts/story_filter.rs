//! Quality compares two sets of answers. Only the two algorithms that
//! returned the same lists enter the paired time and memory comparison.
use super::{Group, call_tables::Tables, generated, grouped, number, panel, scaled_panel};
use crate::compare::{story_search::filter, trials::metric};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut scores = String::from(
        "| Catalog | Method | Hit rate ↑ | Recall ↑ | NDCG ↑ | Matches | Empty ↓ | Full |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut decisions = String::from(
        "| Catalog | Available titles | Scored queries | Skipped | Better | Tied | Worse |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut warm = String::from(
        "| Catalog | ns/query ↓ | Paired Δ ns | Change | Faster | Queries/s ↑ | Passed? |\n| --- | ---: | ---: | ---: | ---: | ---: | --- |\n",
    );
    let mut sizes = String::from(
        "| Catalog | Index bytes | ID bytes ↓ | Session bytes ↓ | Exit peak bytes ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = Tables::new();
    let (mut ndcg, mut recall, mut means, mut tails, mut peaks, mut scratch) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut viewer = vec![];
    let mut examples = vec![];
    let count = |v: &Value| -> Result<_> { Ok(grouped(v.as_u64().context("missing count")?)) };
    for (i, row) in filter::summaries(data)?.into_iter().enumerate() {
        let title = match (i / 2, row.stride) {
            (0, 256) => "June · 1 in 256",
            (0, 16) => "June · 1 in 16",
            (1, 256) => "July–August · 1 in 256",
            (1, 16) => "July–August · 1 in 16",
            _ => anyhow::bail!("unexpected catalog"),
        };
        let q = &row.quality;
        let mut example = q["first_recovered"].clone();
        anyhow::ensure!(example.is_object(), "missing replacement example");
        example["name"] = title.into();
        example["stride"] = row.stride.into();
        examples.push(example);
        let wins = &q["exact_win_tie_loss"];
        let available = row.documents.div_ceil(row.stride);
        writeln!(
            decisions,
            "| {title} | {} / {} | {} | {} | {} | {} | {} |",
            grouped(available as u64),
            grouped(row.documents as u64),
            count(&q["eligible_queries"])?,
            count(&q["skipped_queries"])?,
            count(&wins[0])?,
            count(&wins[1])?,
            count(&wins[2])?
        )?;
        for (name, method) in [("shortcut", "Shortcut"), ("exact", "Exact")] {
            let list = &q[name];
            let at = &list["at_10"];
            writeln!(
                scores,
                "| {title} | {method} | {:.6} | {:.6} | {:.6} | {} | {} | {} |",
                number(&at["hit_rate"])?,
                number(&at["recall"])?,
                number(&at["ndcg"])?,
                count(&list["matches"])?,
                count(&list["empty_lists"])?,
                count(&list["full_lists"])?
            )?;
        }
        for (groups, key) in [(&mut ndcg, "ndcg"), (&mut recall, "recall")] {
            groups.push(Group {
                title,
                bars: vec![
                    ("Shortcut", number(&q["shortcut"]["at_10"][key])?),
                    ("Exact", number(&q["exact"]["at_10"][key])?),
                ],
            });
        }
        let s = &row.stats;
        let group = |[a, b]: [f64; 2]| Group {
            title,
            bars: vec![("Exclude", a), ("Within", b)],
        };
        let [a, b] = s.mean_ns();
        let [x, y] = s
            .calls_per_second
            .map(|r| grouped(r.round_ties_even() as u64));
        writeln!(
            warm,
            "| {title} | {a:.1} → {b:.1} | {:+.1} | {:+.2}% | {}/6 | {x} → {y} | {} |",
            s.delta_ns(),
            s.change_percent(),
            s.time.faster,
            if row.recommended() { "Yes" } else { "No" }
        )?;
        let rss = times.add(title, s)?;
        let pair = |values: [usize; 2]| values.map(|n| grouped(n as u64)).join(" → ");
        writeln!(
            sizes,
            "| {title} | {} | {} | {} | {} |",
            grouped(row.index_bytes as u64),
            pair(row.id_bytes),
            pair(row.buffers),
            pair(rss.map(|n| (n * 1_048_576.) as usize))
        )?;
        means.push(group([a / 1000., b / 1000.]));
        tails.push(group(s.latency_ns.map(|q| q[2] / 1000.)));
        peaks.push(group(rss));
        scratch.push(group(row.buffers.map(|n| n as f64 / 1024.)));
        let mut record = s.measurements("queries_per_second");
        record["name"] = title.into();
        record["primary"] = row.primary.into();
        record["available"] = available.into();
        record["buffers"] = json!(row.buffers);
        record["setup_ns"] = json!(metric(
            s.rounds.map(|pair| pair.map(|r| r.setup_ns as f64)),
            false
        ));
        viewer.push(record);
    }
    times.generate("story-filter", write)?;
    for (suffix, table) in [
        ("scores", scores),
        ("queries", decisions),
        ("warm", warm),
        ("bytes", sizes),
    ] {
        generated(&format!("design/story-filter-{suffix}.md"), &table, write)?;
    }
    generated(
        "design/story-filter.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    generated(
        "design/story-replacements.json",
        &format!("{}\n", json!(examples)),
        write,
    )?;
    let quality = "Available same-story titles · scale 0–1";
    let clock = "Same results · median of six processes";
    Ok(vec![
        (
            "filter-ndcg",
            scaled_panel("NDCG@10", quality, true, 4, &ndcg, 1.)?,
        ),
        (
            "filter-recall",
            scaled_panel("Recall@10", quality, true, 4, &recall, 1.)?,
        ),
        (
            "filter-warm",
            panel("Warm query (µs)", clock, false, 2, &means)?,
        ),
        (
            "filter-p99",
            panel("Query p99 (µs)", clock, false, 2, &tails)?,
        ),
        (
            "filter-buffers",
            panel(
                "Session (KiB)",
                "Retained buffers · excludes ID list",
                false,
                2,
                &scratch,
            )?,
        ),
        (
            "filter-ram",
            panel("Peak RAM (MiB)", clock, false, 3, &peaks)?,
        ),
    ])
}
