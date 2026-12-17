//! Keep Ten and Full on separate scales. Each reading covers all shoppers.
use super::{
    Group, generated, grouped, list, number, panel,
    shopper::{self, Call},
};
use crate::compare::prefix_reports;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const SIDES: [&str; 2] = ["Lists", "CSR"];
const GROUPS: [&str; 4] = [
    "128 products · Ranking",
    "128 products · Discovery",
    "2,877 products · Ranking",
    "2,877 products · Discovery",
];

fn bars(i: usize, metric: &Value, scale: f64) -> Result<Group> {
    if metric.is_null() {
        return Ok(Group {
            title: [
                "128 · Ranking · unavailable",
                "128 · Discovery · unavailable",
                "2,877 · Ranking · unavailable",
                "2,877 · Discovery · unavailable",
            ][i],
            bars: vec![],
        });
    }
    Ok(shopper::bars(
        GROUPS[i],
        SIDES,
        [
            number(&metric["previous"])? * scale,
            number(&metric["current"])? * scale,
        ],
    ))
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = prefix_reports::replay(dir, false)?;
    let mut costs = shopper::table("Products · Scores · Report", SIDES[0], SIDES[1]);
    let mut heap = String::from(
        "| Products · Scores · Report | Stored scores | Matrix bytes | Allocated bytes ↓ | Heap requests ↓ | Retained bytes ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer = vec![];
    for (i, w) in list(&report["workloads"])?.iter().enumerate() {
        let a = &report["plan"]["catalogs"][i / 4];
        let count = |v: &Value| v.as_u64().map(grouped).context("missing count");
        let name = format!(
            "{} · {} · {}",
            count(&w["products"])?,
            ["Ten", "Full"][i / 2 % 2],
            ["Ranking", "Discovery"][i % 2]
        );
        write!(
            heap,
            "| {name} | {} | {} |",
            count(&w["scores"])?,
            count(&w["score_bytes"])?
        )?;
        for key in ["allocated_bytes", "heap_requests", "retained_bytes"] {
            let pair = serde_json::from_value(w[key].clone())?;
            write!(heap, " {} |", shopper::change(pair))?;
        }
        heap.push('\n');
        let mut m = w["measurements"].clone();
        shopper::append(&mut costs, &name, &m, Call::Report)?;
        for key in ["products", "pool", "kind", "scores", "primary"] {
            m[key] = w[key].clone();
        }
        m["queries"] = a["queries"].clone();
        m["labeled"] = a["labeled"].clone();
        m["labeled_scores"] = report["probes"][i][0]["audit"]["labeled_scores"].clone();
        viewer.push(m);
    }
    ensure!(viewer.len() == 8);
    generated("design/prefix-reports-costs.md", &costs, write)?;
    generated("design/prefix-reports-heap.md", &heap, write)?;
    generated(
        "design/prefix-reports.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let mut figures = vec![];
    for (pool, subtitle, names) in [
        (
            "ten",
            "Ten · at most ten scores per shopper",
            ["prefix-ten-warm", "prefix-ten-p99", "prefix-ten-peak"],
        ),
        (
            "full",
            "Full · all nonzero scores per shopper",
            ["prefix-full-warm", "prefix-full-p99", "prefix-full-peak"],
        ),
    ] {
        for (id, (key, title, scale)) in names.into_iter().zip([
            ("warm_ns", "Warm report (ms)", 1e-6),
            ("p99_ns", "Report p99 (ms)", 1e-6),
            ("peak_mib", "Peak RAM (MiB)", 1.),
        ]) {
            let groups = viewer
                .iter()
                .filter(|s| s["pool"] == pool)
                .enumerate()
                .map(|(i, s)| bars(i, &s[key], scale))
                .collect::<Result<Vec<_>>>()?;
            figures.push((id, panel(title, subtitle, false, 3, &groups)?));
        }
    }
    Ok(figures)
}
