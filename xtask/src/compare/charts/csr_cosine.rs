//! Compare storage, warm time and process peaks at identical ranked answers.
use super::{Group, generated, grouped, list, number, panel, shopper};
use crate::compare::csr_cosine;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const NAMES: [&str; 4] = [
    "128 · Float32",
    "128 · Int8",
    "2,877 · Float32",
    "2,877 · Int8",
];

fn bytes(v: &Value) -> Result<u64> {
    v.as_u64().context("missing logical byte count")
}

fn bars(title: &'static str, dense: f64, csr: f64) -> Group {
    Group {
        title,
        bars: vec![("Dense", dense), ("CSR", csr)],
    }
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = csr_cosine::replay(dir, false)?;
    let mut costs = shopper::table("Index", "Dense", "CSR");
    let mut storage = String::from(
        "| Products · index | Index bytes ↓ | Profile bytes ↓ | Retained caller bytes ↓ | Index + profiles saved ↑ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut catalogs = vec![];
    let mut viewer = vec![];
    let (mut resident, mut peak, mut warm, mut tail) = (vec![], vec![], vec![], vec![]);
    let workloads = list(&report["workloads"])?;
    ensure!(workloads.len() == NAMES.len());
    for (i, (name, w)) in NAMES.into_iter().zip(workloads).enumerate() {
        let case = &report["plan"]["cases"][i / 2];
        if i % 2 == 0 {
            catalogs.push(json!({
                "items":case["items"],"width":case["width"],"nonzero":case["product_nnz"]
            }));
        }
        let out = &w["outputs"];
        let pair =
            |key: &str| -> Result<[u64; 2]> { Ok([bytes(&out[0][key])?, bytes(&out[1][key])?]) };
        let index = pair("index_bytes")?;
        let profiles = pair("profile_bytes")?;
        let session = pair("session_bytes")?;
        let ids = pair("id_bytes")?;
        let caller = [0, 1].map(|j| ids[j] + session[j]);
        let shared = [0, 1].map(|j| index[j] + profiles[j]);
        ensure!(json!(shared) == w["index_and_profiles_bytes"]);
        let text = |[d, c]: [u64; 2]| format!("{} → {}", grouped(d), grouped(c));
        writeln!(
            storage,
            "| {name} | {} | {} | {} | {:.2}% |",
            text(index),
            text(profiles),
            text(caller),
            number(&w["storage_saved_percent"])?
        )?;
        resident.push(bars(
            name,
            shared[0] as f64 / 1_048_576.,
            shared[1] as f64 / 1_048_576.,
        ));
        let mut m = w["measurements"].clone();
        shopper::append(&mut costs, name, &m, Some("Index and caller setup ms ↓"))?;
        for (key, scale, groups) in [
            ("warm_ns", 0.001, &mut warm),
            ("p99_ns", 0.001, &mut tail),
            ("peak_mib", 1., &mut peak),
        ] {
            if key == "peak_mib" && m[key].is_null() {
                groups.push(Group {
                    title: [
                        "128 · Float32 · unavailable",
                        "128 · Int8 · unavailable",
                        "2,877 · Float32 · unavailable",
                        "2,877 · Int8 · unavailable",
                    ][i],
                    bars: vec![],
                });
            } else {
                groups.push(bars(
                    name,
                    number(&m[key]["previous"])? * scale,
                    number(&m[key]["current"])? * scale,
                ));
            }
        }
        m["name"] = name.into();
        m["primary"] = w["primary"].clone();
        m["passes"] = case["passes"].clone();
        m["caller_bytes"] = json!(caller);
        m["shared_bytes"] = json!(shared);
        viewer.push(m);
    }
    generated("design/csr-cosine-costs.md", &costs, write)?;
    generated("design/csr-cosine-storage.md", &storage, write)?;
    generated(
        "design/csr-cosine-budget.json",
        &format!("{}\n", json!(catalogs)),
        write,
    )?;
    generated(
        "design/csr-cosine-costs.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let mut figures = vec![
        (
            "csr-cosine-storage",
            panel(
                "Storage (MiB)",
                "Index and shopper profiles · logical size",
                false,
                3,
                &resident,
            )?,
        ),
        (
            "csr-cosine-ram",
            panel(
                "Peak RAM (MiB)",
                "Throughput processes · through exit",
                false,
                3,
                &peak,
            )?,
        ),
    ];
    // Deliberately give each catalog its own linear scale. One scale over
    // both sizes can shrink the small catalog's entire comparison to a pixel.
    for (offset, subtitle, warm_id, tail_id) in [
        (
            0,
            "128 products · 4 passes × 3,351 shoppers",
            "csr-cosine-warm-128",
            "csr-cosine-p99-128",
        ),
        (
            2,
            "2,877 products · 1 pass × 3,602 shoppers",
            "csr-cosine-warm-2877",
            "csr-cosine-p99-2877",
        ),
    ] {
        let range = offset..offset + 2;
        figures.push((
            warm_id,
            panel("Warm call (µs)", subtitle, false, 1, &warm[range.clone()])?,
        ));
        figures.push((
            tail_id,
            panel("Shopper p99 (µs)", subtitle, false, 1, &tail[range])?,
        ));
    }
    Ok(figures)
}
