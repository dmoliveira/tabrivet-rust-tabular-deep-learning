//! The purchase studies have different policies. Keep metric
//! directions, cutoffs, conversion to percent and paired ordering identical.
use super::number;
use anyhow::Result;
use serde_json::Value;
use std::fmt::{Display, Write};

pub(super) fn quality(
    w: &Value,
    population: impl Display,
    rules: &[(&str, &str)],
    scores: &mut String,
    exposure: &mut String,
) -> Result<()> {
    for &(rule, label) in rules {
        let report = &w["methods"][rule]["report"];
        let q = &report["recommendations"];
        let at = &q["ranking"]["at_k"];
        let d = &report["at_k"];
        let a = &q["exposure"][0];
        let b = &q["exposure"][1];
        // The two purchase-age archives predate MAP.
        let map = match at[0].get("map") {
            None => String::new(),
            Some(v) => format!(" {:.5} |", number(v)?),
        };
        writeln!(
            scores,
            "| {population} | {label} | {:.5} |{map} {:.2}% | {} / {} | {} | {} / {} | {} |",
            number(&at[0]["ndcg"])?,
            number(&at[1]["recall"])? * 100.,
            d[0]["repeat_hits"],
            d[0]["new_hits"],
            d[0]["groups_with_new_hit"],
            d[1]["repeat_hits"],
            d[1]["new_hits"],
            d[1]["groups_with_new_hit"]
        )?;
        writeln!(
            exposure,
            "| {population} | {label} | {} | {} | {} | {} | {} | {} |",
            a["returned"],
            a["lists_shorter_than_k"],
            a["distinct_items"],
            b["returned"],
            b["lists_shorter_than_k"],
            b["distinct_items"]
        )?;
    }
    Ok(())
}

pub(super) fn paired(table: &mut String, columns: &str, effect: &Value) -> Result<()> {
    for (metric, label) in [("ndcg10", "NDCG@10"), ("recall50", "Recall@50")] {
        let s = &effect[metric];
        writeln!(
            table,
            "| {columns} | {label} | {:.5} | {:.5} | {:+.5} | [{:+.5}, {:+.5}] | {} / {} / {} |",
            number(&s["means"][1])?,
            number(&s["means"][0])?,
            number(&s["mean_delta"])?,
            number(&s["ci95"][0])?,
            number(&s["ci95"][1])?,
            s["wins"],
            s["ties"],
            s["losses"]
        )?;
    }
    Ok(())
}

pub(super) fn discovery(table: &mut String, columns: &str, p: &Value) -> Result<()> {
    writeln!(
        table,
        "| {columns} | {} / {} | {} / {} | {} / {} | {} / {} |",
        p["gained_first_new"][0],
        p["lost_all_new"][0],
        p["gained_first_new"][1],
        p["lost_all_new"][1],
        p["new_hits_delta"][0],
        p["new_hits_delta"][1],
        p["repeat_hits_delta"][0],
        p["repeat_hits_delta"][1]
    )?;
    Ok(())
}

pub(super) fn costs(
    table: &mut String,
    columns: &str,
    costs: &Value,
    rule: &str,
    rounds: usize,
    build: (&str, &str),
) -> Result<()> {
    for (key, label) in [
        ("prefix_ms", "Prefix ms"),
        build,
        ("retrieval_ms", "Batch ms"),
        ("wall_ms", "Wall ms"),
        ("peak_mib", "Peak MiB"),
        ("p50_us", "p50 µs"),
        ("p95_us", "p95 µs"),
        ("p99_us", "p99 µs"),
    ] {
        let r = &costs[key];
        let range = |x: &Value| -> Result<String> {
            let median = number(&x["median"])?;
            let digits = if median != 0. && median.abs() < 0.001 {
                4
            } else {
                3
            };
            Ok(format!(
                "{median:.digits$} [{:.3}, {:.3}]",
                number(&x["min"])?,
                number(&x["max"])?
            ))
        };
        let pct = number(&r["paired_pct"]["median"])?;
        let digits = if pct != 0. && pct.abs() < 0.005 { 4 } else { 2 };
        writeln!(
            table,
            "| {columns} | {label} | {} | {} | {} | {pct:+.digits$}% | {}/{rounds} |",
            range(&r["count"])?,
            range(&r[rule])?,
            range(&r["paired"])?,
            r["lower"]
        )?;
    }
    Ok(())
}
