//! The same top 50 with and without the zero-score tail. Cross-check
//! eligible overlaps and caller sizes against the earlier layout study.
use super::{
    generated, grouped, panel,
    shopper::{CATALOGS, bars, change},
};
use crate::compare::{calls::Events, digest};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, fs, path::Path};

const AUDITED: &str = "2f5fde725a4896d31f4b16f254b740c5c4da8e06b67fa84585a736b1a748ec37";
const LABELS: [&str; 2] = ["Full", "Positive"];

pub(super) fn records(dir: &Path) -> Result<Vec<Value>> {
    let path = dir.join("positive-cosine.jsonl");
    ensure!(digest(&path)? == AUDITED, "changed positive cosine records");
    let records = fs::read_to_string(path)?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<Value>>>()?;
    ensure!(records.len() == CATALOGS.len() * 2);
    Ok(records)
}

pub(super) fn figures(
    records: &[Value],
    report: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let protocol = digest(Path::new("benchmarks/positive-cosine-protocol.md"))?;
    let mut table = String::from(
        "| Products · precision | Cosines normalized ↓ | Suggestions | Shortened lists | Now empty | CSV bytes ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut divisions, mut volume) = (vec![], vec![]);
    let count = |x: &Value| x.as_u64().context("missing positive cosine count");
    for (i, name) in CATALOGS.into_iter().enumerate() {
        let w = &report["workloads"][i];
        let case = &report["plan"]["cases"][i / 2];
        let overlap = &report["plan"]["overlap"][i];
        let first = &records[2 * i];
        let full = &first["answers"]["full"];
        let prefix = &first["answers"]["positive"];
        let pairs: [u64; 2] = serde_json::from_value(first["pairs"].clone())?;
        let results = [count(&full["results"])?, count(&prefix["results"])?];
        let shortened = count(&prefix["shortened"])?;
        let empty = count(&prefix["empty"])?;
        let csv = &first["csv"];
        let bytes = [count(&csv[0]["bytes"])?, count(&csv[1]["bytes"])?];
        ensure!(
            full["items"] == w["items"]
                && full["precision"] == w["precision"]
                && full["answers_sha256"] == w["outputs"][0]["answers_sha256"]
                && full["results"] == case["results"]
                && pairs[0] == case["eligible_pairs"]
                && pairs[1] == overlap["shared"]
                && results[1] + count(&overlap["zeros"])? == results[0]
                && empty <= shortened
                && shortened <= count(&case["shoppers"])?,
            "changed full lists or overlap counts for {name}"
        );
        for (side, mode) in ["rows", "postings"].into_iter().enumerate() {
            let record = &records[2 * i + side];
            ensure!(
                record["mode"] == mode
                    && record["protocol_sha256"] == protocol
                    && record["calls"] == case["shoppers"]
                    && record["index_bytes"] == w["index_bytes"][side]
                    && record["caller_bytes"] == w["caller_bytes"][side]
                    && record["pairs"] == first["pairs"]
                    && record["answers"] == first["answers"]
                    && record["csv"] == *csv
                    && record["probes"]
                        == json!(results.map(|n| json!({"results":n,"events":Events::default()}))),
                "changed {name} {mode} positive cosine answers, capacity or heap use"
            );
        }
        writeln!(
            table,
            "| {name} | {} | {} | {} | {} | {} |",
            change(pairs),
            change(results),
            grouped(shortened),
            grouped(empty),
            change(bytes)
        )?;
        divisions.push(bars(name, LABELS, pairs.map(|n| n as f64 / 1e6)));
        volume.push(bars(name, LABELS, bytes.map(|n| n as f64 / 1_048_576.)));
    }
    generated("design/positive-cosine.md", &table, write)?;
    Ok(vec![
        (
            "positive-cosine-divisions",
            panel(
                "Divisions (millions)",
                "Eligible dots normalized · top 50",
                false,
                4,
                &divisions,
            )?,
        ),
        (
            "positive-cosine-csv",
            panel(
                "Live CSV (MiB)",
                "All requests · including empty rows",
                false,
                4,
                &volume,
            )?,
        ),
    ])
}
