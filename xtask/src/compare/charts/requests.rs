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
    figures.extend(speed(data, write)?);
    Ok(figures)
}

fn speed(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    use crate::compare::trials::Metric;
    use requests::speed::Summary;
    let rows = requests::speed::archived(data)?;
    let labels = ["Session · 1", "Serial · 4", "Parallel · 4", "Parallel · 16"];
    let mut time = String::from(
        "| Call | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | p99.9 µs ↓ | Over 100 µs ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut cost = String::from(
        "| Call | Shoppers/s ↑ | Wall s ↓ | Peak MiB ↓ | Paired peak Δ ↓ | Lower peak |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut paired = String::from(
        "| Call | p50 Δ µs ↓ | p99 Δ µs ↓ | Shoppers/s Δ ↑ | Wall Δ s ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let pair = |m: &Metric, n| format!("{:.n$} → {:.n$}", m.previous, m.current);
    let change = |m: &Metric, n| format!("{:+.n$} ({}/6)", m.paired_delta, m.wins);
    for (label, r) in labels.into_iter().zip(&rows) {
        writeln!(
            time,
            "| {label} | {} | {} | {} | {} | {:.3}% → {:.3}% |",
            pair(&r.p50_us, 2),
            pair(&r.p95_us, 2),
            pair(&r.p99_us, 2),
            r.p999_us
                .as_ref()
                .map(|m| pair(m, 2))
                .unwrap_or_else(|| "—".into()),
            r.late_percent.previous,
            r.late_percent.current
        )?;
        writeln!(
            cost,
            "| {label} | {} → {} | {} | {} | {:+.3} | {}/6 |",
            super::grouped(r.rows_per_second.previous.round() as u64),
            super::grouped(r.rows_per_second.current.round() as u64),
            pair(&r.wall_seconds, 3),
            pair(&r.peak_mib, 2),
            r.peak_mib.paired_delta,
            r.peak_mib.wins
        )?;
        writeln!(
            paired,
            "| {label} | {} | {} | {} | {} |",
            change(&r.p50_us, 3),
            change(&r.p99_us, 3),
            change(&r.rows_per_second, 0),
            change(&r.wall_seconds, 3)
        )?;
    }
    generated("design/shelves-time.md", &time, write)?;
    generated("design/shelves-cost.md", &cost, write)?;
    generated("design/shelves-pairs.md", &paired, write)?;
    generated("design/shelves.json", &format!("{}\n", json!(rows)), write)?;
    let mut compat = String::from(
        "| Call | p50 µs ↓ | Paired Δ µs ↓ | p95 µs ↓ | Paired Δ µs ↓ | Peak MiB ↓ | Paired Δ MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (label, r) in labels
        .into_iter()
        .zip(requests::speed::compatibility(data)?)
    {
        writeln!(
            compat,
            "| {label} | {} | {} | {} | {} | {} | {} |",
            pair(&r.p50_us, 3),
            change(&r.p50_us, 3),
            pair(&r.p95_us, 3),
            change(&r.p95_us, 3),
            pair(&r.peak_mib, 3),
            change(&r.peak_mib, 3),
        )?;
    }
    generated("design/query-compat.md", &compat, write)?;
    let groups = |get: fn(&Summary) -> &Metric, scale: f64| {
        labels
            .into_iter()
            .zip(&rows)
            .map(|(title, r)| {
                let m = get(r);
                Group {
                    title,
                    bars: vec![
                        ("Before", m.previous / scale),
                        ("Adaptive", m.current / scale),
                    ],
                }
            })
            .collect::<Vec<_>>()
    };
    let note = "Online Retail · median of six rounds per version";
    Ok(vec![
        (
            "shelves-p50",
            panel("p50 (µs)", note, false, 2, &groups(|r| &r.p50_us, 1.))?,
        ),
        (
            "shelves-p99",
            panel("p99 (µs)", note, false, 2, &groups(|r| &r.p99_us, 1.))?,
        ),
        (
            "shelves-rate",
            panel(
                "Throughput",
                "Thousand shoppers/s · median of six rounds",
                true,
                2,
                &groups(|r| &r.rows_per_second, 1000.),
            )?,
        ),
        (
            "shelves-ram",
            panel(
                "Peak RAM (MiB)",
                note,
                false,
                2,
                &groups(|r| &r.peak_mib, 1.),
            )?,
        ),
    ])
}
