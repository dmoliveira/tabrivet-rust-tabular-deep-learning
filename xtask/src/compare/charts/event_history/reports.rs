//! Bind report costs to the exact scores, visitors and discovery metrics.
#[path = "../../../../../benchmarks/native/event_history/report_checks.rs"]
mod checks;

use super::{Group, Probe, WindowStudy, generated, grouped, panel};
use crate::compare::calls::json_digest;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fmt::Write, path::Path};

const AUDITED: [&str; 2] = [
    "9578984d5a93f093029d6770afdb895e6be5e5717b0a9b5c2adb08faa70af65d",
    "25d80d91767dda74b0687fb455d0e8763700fc797090497036dcec32d5562f50",
];
// SHA-256 of the 16 binary visit digests from an independent reconstruction,
// in protocol order. A visitor records six little-endian u64s per callback.
const VISITS: &str = "2ad922c5d44c2ddc0402058a403d49d8119c64a3616970442a457c8b9d52dd7a";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    days: [u32; 2],
    window_sha256: String,
    graphs: [Graph; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Graph {
    method: String,
    graph_sha256: String,
    candidates_sha256: String,
    pairs: [Pair; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    mode: String,
    report: Value,
    probes: [Probe; 2],
}

impl Pair {
    fn check(&self, mode: &str, primary: bool, trace: &mut Sha256) -> Result<Value> {
        let ranking = &self.report["recommendations"]["ranking"];
        let count = |key: &str| ranking[key].as_u64().context("missing ranking count");
        let queries = count("groups")?;
        let buyers = queries - count("skipped_zero_gain")?;
        let lengths = if mode == "Study" { 2 } else { 50 };
        let [lists, csr] = &self.probes;
        let hash = lists.answers["visits_sha256"].as_str().context("visits")?;
        ensure!(self.mode == mode.to_ascii_lowercase() && hash.len() == 64);
        trace.update(hex::decode(hash)?);
        let answers = json!({
            "visits":buyers * lengths, "visits_sha256":hash,
            "report_sha256":json_digest(&self.report)?,
        });
        for (name, p) in ["lists", "csr"].into_iter().zip(&self.probes) {
            ensure!(
                p.method == name
                    && p.answers == answers
                    && p.balanced()
                    && p.drop.frees == 3
                    && p.retained_bytes == 160 * lengths,
                "changed {name} report, visits or heap accounting"
            );
        }
        let [bytes, requests] = if primary { [50, 5] } else { [100, 100] };
        ensure!(
            csr.build.allocated_bytes * 100 <= lists.build.allocated_bytes * bytes
                && csr.requests() * 100 <= lists.requests() * requests
                && csr.retained_bytes <= lists.retained_bytes,
            "changed CSR recommendation"
        );
        Ok(json!({
            "lengths":lengths, "queries":queries, "buyers":buyers, "scores":count("rows")?,
            "allocated":[lists.build.allocated_bytes, csr.build.allocated_bytes],
            "requests":[lists.requests(), csr.requests()],
            "retained":[lists.retained_bytes, csr.retained_bytes],
        }))
    }
}

pub(super) fn figures(
    dir: &Path,
    plan: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let mut table = String::from(
        "| Products · day | Graph | Cutoffs | Allocated bytes ↓ | Heap requests ↓ | Retained bytes ↓ |\n| --- | --- | --- | ---: | ---: | ---: |\n",
    );
    let mut viewer = vec![];
    let mut trace = Sha256::new();
    let (mut allocated, mut requests) = (vec![], vec![]);
    for (i, products) in [128, 2877].into_iter().enumerate() {
        let cases = WindowStudy::<Case>::read(dir, plan, "sparse-reports", i, AUDITED[i])?;
        for (j, (case, reference)) in cases.iter().enumerate() {
            let start = case.days[0];
            ensure!(
                reference["days"] == json!(case.days)
                    && reference["window_sha256"] == case.window_sha256
            );
            for (arm, graph) in case.graphs.iter().enumerate() {
                let name = ["Cosine", "BM25"][arm];
                let method = name.to_ascii_lowercase();
                let expected = &reference["methods"][&method];
                ensure!(
                    graph.method == method
                        && reference["graphs"][&method]["sha256"] == graph.graph_sha256
                        && expected["candidates_sha256"] == graph.candidates_sha256,
                    "changed {name} graph or score matrix"
                );
                let [study, sweep] = &graph.pairs;
                checks::verify(
                    &study.report,
                    &sweep.report,
                    &expected["report"],
                    (start == 304).then_some(products),
                    arm,
                )?;
                for (mode, pair) in [("Study", study), ("Sweep", sweep)] {
                    let primary = (products, start, arm, mode) == (2877, 304, 1, "Sweep");
                    let mut row = pair.check(mode, primary, &mut trace)?;
                    write!(
                        table,
                        "| {} · {start} | {name} | {mode} |",
                        grouped(products as u64)
                    )?;
                    for key in ["allocated", "requests", "retained"] {
                        let [a, b]: [u64; 2] = serde_json::from_value(row[key].clone())?;
                        write!(table, " {} → {} |", grouped(a), grouped(b))?;
                    }
                    table.push('\n');
                    row["products"] = products.into();
                    row["start"] = start.into();
                    row["graph"] = name.into();
                    viewer.push(row);
                }
                if name == "BM25" {
                    let title = [
                        ["128 products · August", "128 products · October"],
                        ["2,877 products · August", "2,877 products · October"],
                    ][i][j];
                    let group = |metric: fn(&Probe) -> f64| Group {
                        title,
                        bars: vec![
                            ("Lists", metric(&sweep.probes[0])),
                            ("CSR", metric(&sweep.probes[1])),
                        ],
                    };
                    allocated.push(group(|p| p.build.allocated_bytes as f64 / 1024.));
                    requests.push(group(|p| p.requests() as f64));
                }
            }
        }
    }
    ensure!(hex::encode(trace.finalize()) == VISITS, "changed visits");
    generated("design/sparse-reports.md", &table, write)?;
    generated(
        "design/sparse-reports.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let subtitle = "BM25 · evaluate all 50 lengths";
    Ok(vec![
        (
            "sparse-reports-allocated",
            panel("Allocated (KiB)", subtitle, false, 2, &allocated)?,
        ),
        (
            "sparse-reports-requests",
            panel("Heap requests", subtitle, false, 0, &requests)?,
        ),
    ])
}
