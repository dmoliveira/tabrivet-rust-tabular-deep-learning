//! Common checks for the collection worker and offline archive reader.
use anyhow::{Context, Result, ensure};
use serde_json::Value;

// Keep counts and structure exact. Allow only the declared absolute error
// for JSON floating-point scores in the earlier study.
pub fn matches_archive(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|w| matches_archive(v, w)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(v, w)| matches_archive(v, w))
        }
        (a, b) if a.is_f64() && b.is_f64() => {
            (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() <= 1e-12
        }
        (a, b) => a == b,
    }
}

pub fn verify(
    study: &Value,
    sweep: &Value,
    archive: &Value,
    october: Option<usize>,
    arm: usize,
) -> Result<()> {
    ensure!(matches_archive(study, archive), "different buyer report");
    let mut subset = sweep.clone();
    for path in [
        "/at_k",
        "/recommendations/ranking/at_k",
        "/recommendations/exposure",
    ] {
        let scores = subset
            .pointer_mut(path)
            .and_then(Value::as_array_mut)
            .context("missing cutoff array")?;
        ensure!(scores.len() == 50 && scores.iter().enumerate().all(|(i, s)| s["k"] == i + 1));
        scores.retain(|s| s["k"] == 10 || s["k"] == 50);
    }
    ensure!(subset == *study, "cutoffs disagree between Study and Sweep");
    if let Some(products) = october {
        let explorer: Vec<Value> =
            serde_json::from_slice(include_bytes!("../../../design/buyer-bm25.json"))?;
        let counts = explorer
            .iter()
            .find(|c| c["products"] == products && c["cohort"] == "all")
            .context("missing October explorer reference")?;
        for (i, score) in sweep["at_k"].as_array().unwrap().iter().enumerate() {
            for kind in ["new", "repeat"] {
                let row = &counts[kind][i];
                ensure!(
                    score[format!("{kind}_hits")] == row["hits"][arm]
                        && score[format!("groups_with_{kind}_hit")] == row["buyers"][arm],
                    "different October {kind} counts at rank {}",
                    i + 1
                );
            }
        }
    }
    Ok(())
}
