//! Show separate measurements for retained size, allocator traffic and peak RSS.
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::story_search::build;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn count(value: &Value) -> Result<u64> {
    value.as_u64().context("missing index count")
}

fn bars(title: &'static str, a: f64, b: f64) -> Group {
    Group {
        title,
        bars: vec![("Before", a), ("Inline", b)],
    }
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = build::replay(dir)?;
    ensure!(
        report["adopt"] == true,
        "index build missed adoption criteria"
    );
    let mut sizes = String::from(
        "| Catalog | Titles | Terms | Postings | Logical bytes | File bytes | Minimum MiB |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut heap = String::from(
        "| Catalog | Before ↓ | Inline ↓ | Change | Fewer allocations | Fewer reallocations |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut events = String::from(
        "| Catalog | Version | Allocations | Reallocations | Frees | Allocated bytes | Freed bytes |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Catalog | Measure ↓ | Before | Inline | Paired Δ | Paired % | Inline lower |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer = vec![];
    let mut budgets = vec![];
    let (mut calls, mut ram, mut time) = (vec![], vec![], vec![]);
    let titles = [
        "June · TF-IDF",
        "June · BM25",
        "July–August · TF-IDF",
        "July–August · BM25",
        "Shared · TF-IDF",
        "Shared · BM25",
        "Unique · TF-IDF",
        "Unique · BM25",
    ];
    for (title, c) in titles.into_iter().zip(list(&report["cases"])?) {
        let index = &c["index"];
        let n = count(&index["documents"])?;
        let terms = count(&index["terms"])?;
        let postings = count(&index["postings"])?;
        let bytes = count(&index["index_bytes"])?;
        let file = count(&index["artifact_bytes"])?;
        let minimum = bytes.max(8 * n).div_ceil(1 << 20);
        writeln!(
            sizes,
            "| {title} | {} | {} | {} | {} | {} | {minimum} |",
            grouped(n),
            grouped(terms),
            grouped(postings),
            grouped(bytes),
            grouped(file)
        )?;
        let [a, b] = [count(&c["requests"][0])?, count(&c["requests"][1])?];
        let probes = &c["probes"];
        let saved = |key: &str| -> Result<String> {
            let x = count(&probes[0]["events"][key])?;
            let y = count(&probes[1]["events"][key])?;
            Ok(grouped(x.checked_sub(y).context("more heap requests")?))
        };
        writeln!(
            heap,
            "| {title} | {} | {} | {:+.2}% | {} | {} |",
            grouped(a),
            grouped(b),
            number(&c["request_percent"])?,
            saved("allocations")?,
            saved("reallocations")?
        )?;
        for (side, label) in ["Before", "Inline"].into_iter().enumerate() {
            let e = &probes[side]["events"];
            write!(events, "| {title} | {label} |")?;
            for key in [
                "allocations",
                "reallocations",
                "frees",
                "allocated_bytes",
                "freed_bytes",
            ] {
                write!(events, " {} |", grouped(count(&e[key])?))?;
            }
            events.push('\n');
        }
        let metrics = &c["costs"];
        for (key, label, digits) in [
            ("operation_ms", "Operation ms", 3),
            ("wall_ms", "Wall ms", 3),
            ("peak_bytes", "Peak bytes", 0),
            ("peak_mib", "Peak MiB", 3),
        ] {
            let m = &metrics[key];
            let change = m["paired_percent"]
                .as_f64()
                .map_or_else(|| "—".to_owned(), |v| format!("{v:+.2}%"));
            writeln!(
                costs,
                "| {title} | {label} | {:.digits$} | {:.digits$} | {:+.digits$} | {change} | {}/6 |",
                number(&m["previous"])?,
                number(&m["current"])?,
                number(&m["paired_delta"])?,
                m["wins"]
            )?;
        }
        let op = &metrics["operation_ms"];
        time.push(bars(
            title,
            number(&op["previous"])?,
            number(&op["current"])?,
        ));
        let peak = &metrics["peak_mib"];
        let name = title.split_once(" · ").context("catalog name")?.0;
        if c["method"] == "bm25" {
            calls.push(bars(name, a as f64, b as f64));
            ram.push(bars(
                name,
                number(&peak["previous"])?,
                number(&peak["current"])?,
            ));
        }
        budgets.push(
            json!({"name":name,"method":c["method"],"titles":n,"terms":terms,
            "postings":postings,"index":bytes,"file":file,"peak":peak["current"]}),
        );
        viewer.push(
            json!({"name":title,"primary":c["primary"],"titles":n,"requests":[a,b],
            "operation_ms":op,"wall_ms":metrics["wall_ms"],"peak_mib":peak}),
        );
    }
    generated("design/story-build-sizes.md", &sizes, write)?;
    generated("design/story-build-requests.md", &heap, write)?;
    generated("design/story-build-events.md", &events, write)?;
    generated("design/story-build-costs.md", &costs, write)?;
    generated(
        "design/story-build-costs.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    generated(
        "design/story-build-budget.json",
        &format!("{}\n", json!(budgets)),
        write,
    )?;
    Ok(vec![
        (
            "build-requests",
            panel(
                "Heap requests",
                "BM25 · allocations plus reallocations",
                false,
                0,
                &calls,
            )?,
        ),
        (
            "build-ram",
            panel(
                "Peak RAM (MiB)",
                "BM25 · median per build and save",
                false,
                3,
                &ram,
            )?,
        ),
        (
            "build-news",
            panel(
                "Operation (ms)",
                "News · median per build and save",
                false,
                2,
                &time[..4],
            )?,
        ),
        (
            "build-controls",
            panel(
                "Operation (ms)",
                "Synthetic · median per build and save",
                false,
                2,
                &time[4..],
            )?,
        ),
    ])
}
