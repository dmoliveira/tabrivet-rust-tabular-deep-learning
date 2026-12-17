//! Shared by the allocation worker and the offline figure checks.
use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub const ARCHIVES: [&str; 2] = [
    "62ebdb175cd7ef4b82192ef357c4af702ff16c6936c68154999a1627ddf572af",
    "0dd8322d047e3276bd7c3234ffe69ba73ba4368ee52c88c0793413e8ea7e1ef9",
];

pub fn all(products: usize) -> Result<[Value; 2]> {
    let index = match products {
        128 => 0,
        2877 => 2,
        _ => bail!("unknown purchase window catalog"),
    };
    let sources: [&[u8]; 2] = [
        include_bytes!("../../results/native-buyer-bm25-lock.json"),
        include_bytes!("../../results/native-buyer-bm25.json"),
    ];
    let mut reports = [Value::Null, Value::Null];
    for (i, bytes) in sources.into_iter().enumerate() {
        ensure!(
            hex::encode(Sha256::digest(bytes)) == ARCHIVES[i],
            "changed purchase window reference"
        );
        let mut data: Value = serde_json::from_slice(bytes)?;
        let report = if i == 0 {
            data["rehearsal"][index].take()
        } else {
            data["cases"][index]["report"].take()
        };
        let start = [243, 304][i];
        ensure!(
            report["cohort"] == "all"
                && report["history"]["columns"] == products
                && report["days"] == json!([start, start + 61])
        );
        reports[i] = report;
    }
    Ok(reports)
}
