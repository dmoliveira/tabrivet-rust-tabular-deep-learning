//! Cumulative heap traffic and retained capacity are different quantities.
use super::{
    generated, grouped, list, panel,
    shopper::{self, CATALOGS, change},
};
use crate::compare::live_profiles;
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

const SIDES: [&str; 2] = ["Owned", "Borrowed"];

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = live_profiles::replay(dir, false)?;
    let mut costs = shopper::table("Index", SIDES[0], SIDES[1]);
    let mut heap = String::from(
        "| Products · index | Shoppers | Heap requests ↓ | Allocated bytes ↓ | Caller bytes ↓ | Extra caller bytes ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut viewer, mut traffic, mut retained) = (vec![], vec![], vec![]);
    let workloads = list(&report["workloads"])?;
    ensure!(workloads.len() == CATALOGS.len());
    for (i, (name, w)) in CATALOGS.into_iter().zip(workloads).enumerate() {
        let case = &report["plan"]["cases"][i / 2];
        let shoppers = case["shoppers"].as_u64().context("missing live shoppers")?;
        let requests = serde_json::from_value(w["heap_requests"].clone())?;
        let allocated: [u64; 2] = serde_json::from_value(w["allocated_bytes"].clone())?;
        let caller: [u64; 2] = serde_json::from_value(w["caller_bytes"].clone())?;
        writeln!(
            heap,
            "| {name} | {} | {} | {} | {} | {} |",
            grouped(shoppers),
            change(requests),
            change(allocated),
            change(caller),
            grouped(caller[1] - caller[0]),
        )?;
        traffic.push(shopper::bars(
            name,
            SIDES,
            allocated.map(|n| n as f64 / 1_048_576.),
        ));
        retained.push(shopper::bars(name, SIDES, caller.map(|n| n as f64 / 1024.)));

        let mut m = w["measurements"].clone();
        shopper::append(
            &mut costs,
            name,
            &m,
            shopper::Call::Micros("Caller setup µs ↓"),
        )?;
        m["name"] = name.into();
        m["passes"] = case["passes"].clone();
        for field in [
            "primary",
            "caller_bytes",
            "heap_requests",
            "allocated_bytes",
        ] {
            m[field] = w[field].clone();
        }
        viewer.push(m);
    }
    generated("design/live-profiles-heap.md", &heap, write)?;
    generated("design/live-profiles-costs.md", &costs, write)?;
    generated(
        "design/live-profiles-costs.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let mut figures = shopper::clocks(
        &viewer,
        SIDES,
        "live-profiles-ram",
        [
            ["live-profiles-warm-128", "live-profiles-p99-128"],
            ["live-profiles-warm-2877", "live-profiles-p99-2877"],
        ],
        2,
    )?;
    figures.push((
        "live-profiles-heap",
        panel(
            "Allocated (MiB)",
            "One pass · includes positive growth",
            false,
            3,
            &traffic,
        )?,
    ));
    figures.push((
        "live-profiles-caller",
        panel(
            "Caller (KiB)",
            "Retained buffers per caller · top 50",
            false,
            2,
            &retained,
        )?,
    ));
    Ok(figures)
}
