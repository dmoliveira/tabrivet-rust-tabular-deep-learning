//! Pin the complete logs and the request order for allocation probes.
use super::{retail, rows::Query};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const ANCHORS: &[u8] = include_bytes!("../../selected-history-anchors.json");
pub const DIGEST: &str = "e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca";

#[derive(Serialize, Deserialize)]
pub struct Case {
    pub cutoff: u32,
    pub query: Query,
    pub rows: usize,
    pub nonzeros: usize,
    pub empty_rows: usize,
    pub logical_csr_bytes: usize,
    pub sha256: String,
}

pub struct List {
    pub case: Case,
    pub ids: Vec<u64>,
}

pub fn load(data: &Path) -> Result<(retail::Retail, [List; 6])> {
    ensure!(
        hex::encode(Sha256::digest(ANCHORS)) == DIGEST,
        "changed history reference"
    );
    let reference: Value = serde_json::from_slice(ANCHORS)?;
    let inputs = retail::load(data)?;
    let catalog = reference["catalogs"]
        .as_array()
        .context("missing catalogs")?
        .iter()
        .find(|c| c["products"] == inputs.names.len())
        .context("unknown catalog")?;
    for name in ["catalog", "events"] {
        let bytes = fs::read(data.join(format!("{name}.csv")))?;
        ensure!(
            catalog["csv_sha256"][name] == hex::encode(Sha256::digest(bytes)),
            "changed {name}.csv"
        );
    }
    let cases: [Case; 6] = serde_json::from_value(catalog["cases"].clone())?;
    let lists = cases.map(|case| List {
        ids: case.query.ids(&inputs.events, case.cutoff),
        case,
    });
    Ok((inputs, lists))
}
