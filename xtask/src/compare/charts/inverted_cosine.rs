//! Ready-made queries: count full posting visits separately from the
//! eligible products they touch, and separate shared from private storage.
use super::{
    generated, grouped, list, panel,
    shopper::{self, CATALOGS, change},
};
use crate::compare::inverted_cosine;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const SIDES: [&str; 2] = ["Rows", "Postings"];

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = inverted_cosine::replay(dir, false)?;
    let mut costs = shopper::table("Products · precision", SIDES[0], SIDES[1]);
    let mut storage = String::from(
        "| Products · precision | Index bytes ↓ | Profile bytes | Caller bytes ↓ | Extra bytes per caller ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut work = String::from(
        "| Products · precision | Query words | Posting visits | Eligible with overlap | Eligible without overlap | Zero scores returned |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut viewer, mut shared, mut retained) = (vec![], vec![], vec![]);
    let workloads = list(&report["workloads"])?;
    ensure!(workloads.len() == CATALOGS.len());
    for (i, (name, w)) in CATALOGS.into_iter().zip(workloads).enumerate() {
        let case = &report["plan"]["cases"][i / 2];
        let counts = &report["plan"]["overlap"][i];
        let count = |v: &Value| v.as_u64().map(grouped).context("missing count");
        writeln!(
            work,
            "| {name} | {} | {} | {} | {} | {} |",
            count(&counts["work"]["query_nonzeros"])?,
            count(&counts["work"]["posting_visits"])?,
            count(&counts["shared"])?,
            count(&counts["disjoint"])?,
            count(&counts["zeros"])?,
        )?;
        let index: [u64; 2] = serde_json::from_value(w["index_bytes"].clone())?;
        let caller: [u64; 2] = serde_json::from_value(w["caller_bytes"].clone())?;
        writeln!(
            storage,
            "| {name} | {} | {} | {} | {} |",
            change(index),
            count(&w["outputs"][0]["profile_bytes"])?,
            change(caller),
            grouped(caller[1] - caller[0]),
        )?;
        let kib = |pair: [u64; 2]| shopper::bars(name, SIDES, pair.map(|n| n as f64 / 1024.));
        shared.push(kib(index));
        retained.push(kib(caller));
        let mut m = w["measurements"].clone();
        shopper::append(
            &mut costs,
            name,
            &m,
            shopper::Call::Micros("Index and caller setup µs ↓"),
        )?;
        m["name"] = name.into();
        m["passes"] = case["passes"].clone();
        for field in ["primary", "caller_bytes", "index_bytes"] {
            m[field] = w[field].clone();
        }
        viewer.push(m);
    }
    generated("design/inverted-cosine-work.md", &work, write)?;
    generated("design/inverted-cosine-storage.md", &storage, write)?;
    generated("design/inverted-cosine-costs.md", &costs, write)?;
    generated(
        "design/inverted-cosine-costs.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let mut figures = shopper::clocks(
        &viewer,
        SIDES,
        "inverted-cosine-ram",
        [
            ["inverted-cosine-warm-128", "inverted-cosine-p99-128"],
            ["inverted-cosine-warm-2877", "inverted-cosine-p99-2877"],
        ],
        2,
    )?;
    figures.push((
        "inverted-cosine-index",
        panel(
            "Index (KiB)",
            "Shared product index only",
            false,
            2,
            &shared,
        )?,
    ));
    figures.push((
        "inverted-cosine-caller",
        panel(
            "Caller (KiB)",
            "Search buffers and eligible IDs · top 50",
            false,
            2,
            &retained,
        )?,
    ));
    let records = super::positive_cosine::records(dir)?;
    figures.extend(super::positive_cosine::figures(&records, &report, write)?);
    figures.extend(super::tiled_cosine::figures(dir, &records, &report, write)?);
    Ok(figures)
}
