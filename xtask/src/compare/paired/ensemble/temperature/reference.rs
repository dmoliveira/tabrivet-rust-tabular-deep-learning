//! Replay the separate scikit-learn fit on the locked decimal probabilities.
//! Illustrate a shared guess and every mistake where both probabilities
//! move together. Examples are selected from the locked test outputs only.
use super::{Data, Dataset, Record, Study, digest, predictions, scores};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path};

const REFERENCE: &str = "898673a3d057a5c723dcbd3b35cd18c6a6f1ebcf75037c33ac8ee42fec0669c6";

// Normalize both parts by the full test count so that they add to the
// reported mean, even though the two subsets have very different sizes.
fn contributions(case: &Record, y: &[usize], test: &Value) -> Result<Value> {
    let output = case.test.as_ref().context("test exports")?;
    let k = case.dataset.classes();
    let mut result = json!({});
    for (name, text) in [("raw", &output.raw), ("scaled", &output.scaled)] {
        let rows = predictions::predictions(text.as_bytes(), y.len(), k)?;
        let mut parts = [0., 0.];
        let mut misses = 0;
        for (row, &actual) in rows.chunks_exact(k + 1).zip(y) {
            let missed = usize::from(row[0] as usize != actual);
            parts[missed] -= row[1 + actual].max(1e-15).ln();
            misses += missed;
        }
        let parts = parts.map(|x| x / y.len() as f64);
        let loss = test[name]["log_loss"].as_f64().context("test log loss")?;
        ensure!((parts[0] + parts[1] - loss).abs() <= 1e-12);
        ensure!(result["misses"].is_null() || result["misses"] == misses);
        result["misses"] = json!(misses);
        result["rows"] = json!(y.len());
        result[name] = json!(parts);
    }
    Ok(result)
}

fn illustrations(case: &Record, y: &[usize]) -> Result<Value> {
    let output = case.test.as_ref().context("test exports")?;
    let raw = predictions::predictions(output.raw.as_bytes(), y.len(), 10)?;
    let scaled = predictions::predictions(output.scaled.as_bytes(), y.len(), 10)?;
    let rows = raw.as_chunks::<11>().0;
    let adjusted = scaled.as_chunks::<11>().0;
    let miss = rows
        .iter()
        .zip(y)
        .position(|(a, &actual)| a[0] as usize != actual)
        .context("no missed digit")?;
    let winner = rows[miss][0] as usize;
    let hit = rows
        .iter()
        .zip(y)
        .position(|(a, &actual)| a[0] as usize == winner && actual == winner)
        .context("no correct example for this digit")?;
    let text = fs::read_to_string(Dataset::Digits.source().join("test.csv"))?;
    let example = |i: usize| -> Result<_> {
        let line = text.lines().nth(i + 1).context("missing grid")?;
        let pixels = line
            .split(',')
            .take(64)
            .map(str::parse::<u8>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(pixels.len() == 64 && pixels.iter().all(|&v| v <= 16));
        Ok(
            json!({"row":i+1,"pixels":pixels,"actual":y[i],"winner":rows[i][0] as usize,
            "raw":rows[i][1..],"scaled":adjusted[i][1..]}),
        )
    };
    let mut examples = vec![example(miss)?, example(hit)?];
    for (i, &actual) in y.iter().enumerate() {
        let guess = rows[i][0] as usize;
        let change = |digit: usize| adjusted[i][digit + 1] - rows[i][digit + 1];
        let (a, b) = (change(guess), change(actual));
        if guess != actual && ((a > 0. && b > 0.) || (a < 0. && b < 0.)) {
            examples.push(example(i)?);
        }
    }
    Ok(
        json!({"seed":case.seed,"temperature":case.temperature.parameters.temperature,
        "examples":examples}),
    )
}

pub(super) fn compare(
    root: &Path,
    study: &Study,
    data: &[Data; 2],
    mut report: Value,
) -> Result<Value> {
    let path = root.join("shared-temperature-sklearn.json");
    ensure!(digest(&path)? == REFERENCE, "changed scikit-learn fit");
    let reference: Value = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(
        reference["sklearn"] == "1.8.0"
            && reference["lock_sha256"] == study.lock_sha256
            && reference["cases"].as_array().is_some_and(|v| v.len() == 6),
        "different reference models"
    );
    let mut examples = Vec::new();
    for (i, d) in data.iter().enumerate() {
        let test = d.test()?;
        let k = d.dataset.classes();
        for j in 0..3 {
            let n = 3 * i + j;
            let case = &study.cases[n];
            let fit = &reference["cases"][n];
            let row = &mut report["cases"][n];
            let t = fit["sklearn_temperature"]
                .as_f64()
                .context("no reference temperature")?;
            ensure!(
                fit["dataset"] == row["dataset"]
                    && fit["seed"] == row["seed"]
                    && fit["native_temperature"] == row["temperature"]
                    && t.ln().abs() <= 10.,
                "different scikit-learn case"
            );
            row["sklearn_temperature"] = json!(t);
            row["contributions"] = contributions(case, &test, &row["test"])?;
            for (name, labels, output) in [
                ("calibration", &d.labels, &case.calibration),
                ("test", &test, case.test.as_ref().context("test outputs")?),
            ] {
                let (metrics, delta) = scores::reference(output, labels, k, t)?;
                let expected = json!({"raw":row[name]["raw"],"native":row[name]["scaled"],
                    "sklearn":metrics,"max_probability_delta":delta});
                ensure!(
                    scores::same(&expected, &fit[name]),
                    "different {name} reference for case {n}"
                );
                // Print Python's original observations, not the replay's last bit.
                row[name]["sklearn"] = fit[name]["sklearn"].clone();
                row[name]["max_probability_delta"] = fit[name]["max_probability_delta"].clone();
            }
            if d.dataset == Dataset::Digits {
                examples.push(illustrations(case, &test)?);
            }
        }
    }
    report["examples"] = json!(examples);
    Ok(report)
}
