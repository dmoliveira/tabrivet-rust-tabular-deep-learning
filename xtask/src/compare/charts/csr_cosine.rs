//! Compare storage, warm time and process peaks at identical ranked answers.
use super::{
    generated, list, number, panel,
    shopper::{self, CATALOGS, change},
};
use crate::compare::csr_cosine;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const SIDES: [&str; 2] = ["Dense", "CSR"];

fn bytes(v: &Value) -> Result<u64> {
    v.as_u64().context("missing logical byte count")
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = csr_cosine::replay(dir, false)?;
    let mut costs = shopper::table("Index", SIDES[0], SIDES[1]);
    let mut storage = String::from(
        "| Products · index | Index bytes ↓ | Profile bytes ↓ | Retained caller bytes ↓ | Index + profiles saved ↑ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut catalogs = vec![];
    let mut viewer = vec![];
    let mut resident = vec![];
    let workloads = list(&report["workloads"])?;
    ensure!(workloads.len() == CATALOGS.len());
    for (i, (name, w)) in CATALOGS.into_iter().zip(workloads).enumerate() {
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
        writeln!(
            storage,
            "| {name} | {} | {} | {} | {:.2}% |",
            change(index),
            change(profiles),
            change(caller),
            number(&w["storage_saved_percent"])?
        )?;
        resident.push(shopper::bars(
            name,
            SIDES,
            shared.map(|b| b as f64 / 1_048_576.),
        ));
        let mut m = w["measurements"].clone();
        shopper::append(
            &mut costs,
            name,
            &m,
            shopper::Call::Index("Index and caller setup ms ↓"),
        )?;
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
    let mut figures = vec![(
        "csr-cosine-storage",
        panel(
            "Storage (MiB)",
            "Index and shopper profiles · logical size",
            false,
            3,
            &resident,
        )?,
    )];
    figures.extend(shopper::clocks(
        &viewer,
        SIDES,
        "csr-cosine-ram",
        [
            ["csr-cosine-warm-128", "csr-cosine-p99-128"],
            ["csr-cosine-warm-2877", "csr-cosine-p99-2877"],
        ],
        1,
    )?);
    Ok(figures)
}
