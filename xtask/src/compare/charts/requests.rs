//! Recompute warm request charts and the deadline explorer from the
//! individual durations, checked against both validation populations.
use super::{
    Group,
    candidates::{count, matrix},
    generated,
    hybrid::Window,
    panel,
};
use crate::{candidates::Study, compare::requests};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

const LIMITS_US: &[u32] = &[
    1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 175, 200, 250, 300,
    350, 400, 500, 750, 1000,
];

fn check(study: &requests::Study, original: &Study, i: usize) -> Result<Window> {
    let (window, graph, queries, candidates) = if i == 0 {
        (
            Window {
                items: 128,
                shoppers: 1460,
                buyers: 586,
                purchases: 4767,
            },
            "d57de7e18dcbdd6b9d2f99caca5599cbac4a1b20c6d72f150b5eec51ae17e687",
            "ec4da28e554ed7d788b67acd7956e02f6ddf2a3f2e136bacaa60b22506692090",
            "d6ffbdddce87140e624cfaea0f749c0ecc94e9a98b8ae90616ec2aef66b202be",
        )
    } else {
        (
            Window {
                items: 2877,
                shoppers: 1569,
                buyers: 660,
                purchases: 16519,
            },
            "04defe7db9b9f1762ceba9b1507b4216036fb951bcf7df67f9b045dabe0cf69c",
            "d947ef6fe879db352f09e9eab5b0cba66575980b3c4208d03a8d0050a564f791",
            "5fdc28d73942eae528698824cb61f8901fea173ea9b11737ec125071e985211f",
        )
    };
    let r = &study.report;
    let august = &original.results[2].report;
    ensure!(
        study.catalog_sha256 == original.catalog_sha256
            && study.events_sha256 == original.events_sha256
            && ["window_sha256", "links", "pool", "constant", "start", "end"]
                .iter()
                .all(|&k| r[k] == august[k])
            && r["graph_sha256"] == graph
            && r["queries_sha256"] == queries
            && r["candidates_sha256"] == candidates,
        "unexpected request worker, inputs or rankings"
    );
    for name in ["reference", "queries", "labels", "candidates"] {
        matrix(&r[name], window.shoppers, window.items)?;
    }
    ensure!(
        august["history"]["rows"] == 2 * window.shoppers
            && august["history"]["nonzero"]
                == count(&r["reference"]["nonzero"])? + count(&r["queries"]["nonzero"])?
            && r["labels"]["nonzero"] == window.purchases
            && r["candidates"]["nonzero"] == [65_345, 78_267][i]
            && r["quality"]["ranking"]["rows"] == r["candidates"]["nonzero"],
        "wrong request populations"
    );
    window.check(&r["quality"], &[10, 50])?;
    Ok(window)
}

pub(super) fn figures(
    data: &Path,
    original: &[Study; 2],
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let studies = requests::archived(data)?;
    let mut figures = Vec::new();
    let mut table = String::new();
    let mut explorer = Vec::new();
    let mut charts: [Vec<Group>; 4] = Default::default();
    for (i, study) in studies.iter().enumerate() {
        let window = check(study, &original[i], i)?;
        let samples = data.join(format!("native-requests-{}.jsonl.gz", window.items));
        let rows = study.verify(&samples, LIMITS_US)?;
        let catalog = ["128 products", "2,877 products"][i];
        let mut cases = Vec::new();
        let mut groups: [Group; 4] = std::array::from_fn(|_| Group {
            title: catalog,
            bars: Vec::new(),
        });
        let mut batches = ["4 shoppers", "16 shoppers"].map(|title| Group {
            title,
            bars: Vec::new(),
        });
        if i > 0 {
            table.push('\n');
        }
        writeln!(table, "**{catalog}**\n")?;
        writeln!(
            table,
            "| Shoppers | Method | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Shoppers/s ↑ | Peak MiB ↓ | Wall s ↓ |"
        )?;
        writeln!(
            table,
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        )?;
        for s in rows {
            let label = match s.method {
                "serial" => "Serial",
                "session" => "Session",
                "parallel" => "Parallel",
                _ => anyhow::bail!("unknown retrieval method"),
            };
            let peak = s.peak_mib.context("missing request peak")?;
            writeln!(
                table,
                "| {} | {label} | {:.2} | {:.2} | {:.2} | {:.0} | {peak:.2} | {:.3} |",
                s.batch, s.p50_us, s.p95_us, s.p99_us, s.rows_per_second, s.wall_seconds
            )?;
            if s.batch == 1 {
                groups[0].bars.push((label, s.p50_us));
                groups[1].bars.push((label, s.p99_us));
            } else {
                batches[usize::from(s.batch == 16)]
                    .bars
                    .push((label, s.p50_us));
                if s.batch == 16 {
                    groups[2].bars.push((label, s.rows_per_second / 1000.));
                    groups[3].bars.push((label, peak));
                }
            }
            cases.push(json!({
                "batch":s.batch, "method":s.method, "calls":s.calls_per_round, "met":s.on_time
            }));
        }
        explorer.push(json!({"products":window.items, "cases":cases}));
        figures.push((
            ["requests-compact", "requests-expanded"][i],
            panel(
                catalog,
                "p50 · µs for the batch · median of 8",
                false,
                2,
                &batches,
            )?,
        ));
        for (chart, group) in charts.iter_mut().zip(groups) {
            chart.push(group);
        }
    }
    let demo = json!({"us":LIMITS_US, "studies":explorer});
    generated("design/request-deadlines.json", &format!("{demo}\n"), write)?;
    generated("design/request-times.md", &table, write)?;
    for ((name, title, unit, higher), groups) in [
        (
            "requests-p50",
            "Typical time",
            "1 shopper · p50 µs · median of 8",
            false,
        ),
        (
            "requests-p99",
            "Slow calls",
            "1 shopper · p99 µs · median of 8",
            false,
        ),
        (
            "requests-rate",
            "Throughput",
            "16 per call · thousand shoppers/s · median of 8",
            true,
        ),
        (
            "requests-ram",
            "Peak RAM",
            "16 per call · process MiB · median of 8",
            false,
        ),
    ]
    .into_iter()
    .zip(charts)
    {
        figures.push((name, panel(title, unit, higher, 2, &groups)?));
    }
    Ok(figures)
}
