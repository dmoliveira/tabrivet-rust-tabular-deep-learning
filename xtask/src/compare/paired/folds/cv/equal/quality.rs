//! Combine independently reconstructed per-person losses and integer
//! confusion matrices from the earlier paired exports, including XGBoost.
use super::{super::metrics, Input, K, MODES, Observation};
use crate::compare::paired::folds::{Outcome, Study};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

fn people(study: &Study, fit: &Outcome, fold: Option<usize>) -> Result<Value> {
    let mut matrix = [[0.; 6]; 6];
    let (mut loss, mut mass, mut squares) = (0., 0., 0.);
    let (mut rows, mut min, mut max) = (0, usize::MAX, 0);
    for (&id, p) in &fit.people {
        let sizes = study.locations[&id][1];
        let held = sizes
            .iter()
            .position(|&n| n == p.rows)
            .context("split subject")?;
        ensure!(sizes.iter().sum::<usize>() == p.rows && p.rows > 0);
        if fold.is_some_and(|f| f != held) {
            continue;
        }
        rows += p.rows;
        min = min.min(p.rows);
        max = max.max(p.rows);
        mass += 1.;
        squares += 1. / p.rows as f64;
        loss += p.score.log_loss;
        for (out, counts) in matrix.iter_mut().zip(p.confusion) {
            for (v, n) in out.iter_mut().zip(counts) {
                *v += n as f64 / p.rows as f64;
            }
        }
    }
    ensure!(mass > 0.);
    let mut correct = 0.;
    let mut f1 = 0.;
    for (i, row) in matrix.iter().enumerate() {
        correct += row[i];
        let denom = row.iter().sum::<f64>() + matrix.iter().map(|r| r[i]).sum::<f64>();
        if denom > 0. {
            f1 += 2. * row[i] / denom;
        }
    }
    Ok(
        json!({"kind":"classification","rows":rows,"log_loss":loss/mass,
        "accuracy":correct/mass,"macro_f1":f1/6.,"weight_sum":mass,
        "positive_rows":rows,"zero_rows":0,"effective_rows":mass*mass/squares,
        "min_positive":1./max as f64,"max_weight":1./min as f64}),
    )
}

pub(super) fn compare(study: &Study, cv: &Value) -> Result<Vec<Value>> {
    let mut results = vec![];
    for (i, engine) in ["TabRivet", "XGBoost"].into_iter().enumerate() {
        let old = &cv["previous_motion"][i];
        ensure!(old["engine"] == engine);
        let mut seeds = vec![];
        for fit in study.outcomes("people", engine)? {
            let folds = (0..K)
                .map(|f| people(study, fit, Some(f)))
                .collect::<Result<Vec<_>>>()?;
            let pooled = people(study, fit, None)?;
            ensure!(pooled["weight_sum"] == 17. && pooled["rows"] == 5962);
            let mut mean = metrics::mean("motion", &folds)?;
            mean["kind"] = "classification".into();
            mean["rows"] = pooled["rows"].clone();
            let mean_f1 = fit.people.values().map(|p| p.score.macro_f1).sum::<f64>() / 17.;
            seeds.push(
                json!({"seed":fit.seed,"windows":fit.score,"people":pooled,"folds":folds,
                "equal_fold":mean,"mean_person_f1":mean_f1}),
            );
        }
        let avg = |field: &str| {
            metrics::mean(
                "motion",
                &seeds.iter().map(|s| s[field].clone()).collect::<Vec<_>>(),
            )
        };
        let mean_f1 = seeds
            .iter()
            .map(|s| s["mean_person_f1"].as_f64().unwrap())
            .sum::<f64>()
            / seeds.len() as f64;
        results.push(
            json!({"engine":engine,"windows":old["pooled"],"people":avg("people")?,
            "equal_fold":avg("equal_fold")?,"mean_person_f1":mean_f1,"seeds":seeds}),
        );
    }
    Ok(results)
}

fn check_weighted(expected: &Value, actual: &Value) -> Result<()> {
    let mut want = expected.clone();
    let rows = actual["effective_rows"]
        .as_f64()
        .context("missing effective rows")?;
    ensure!(
        (rows - want["effective_rows"].as_f64().unwrap()).abs() <= 1e-9,
        "wrong effective row count"
    );
    want["effective_rows"] = rows.into();
    metrics::check(&want, actual)
}

/// Normalize only the known CSV digest changes and remove the timing fields.
/// Everything else, including the fitted preprocessing and epochs, must match.
pub(super) fn check(
    row: &Observation,
    original: &Value,
    input: &Input,
    expected: &Value,
) -> Result<Value> {
    let mut plain = row.report.clone();
    let obj = plain.as_object_mut().context("missing report")?;
    let mut weighted = obj
        .remove("weighted")
        .context("missing second evaluation")?;
    let mut reference = original.clone();
    for k in ["elapsed_seconds", "peak_rss_bytes", "peak_rss_mib"] {
        obj.remove(k);
        reference.as_object_mut().unwrap().remove(k);
    }
    reference["source"]["sha256"] = input.sha256.clone().into();
    let weights = weighted.as_object_mut().context("expected weights")?;
    if row.mode == MODES[0] {
        ensure!(weights.remove("column") == Some(json!("share")) && weights.len() == 2);
    } else {
        ensure!(
            weights.remove("column") == Some(json!("subject"))
                && weights.remove("inverse_group_size") == Some(json!(true))
                && weights.len() == 2
        );
    }
    check_weighted(&expected["people"], &weighted["pooled"])?;
    metrics::check(&expected["equal_fold"], &weighted["equal_fold"])?;
    let mut folds = vec![];
    for (id, hashes) in input.splits.iter().enumerate() {
        for (name, hash) in ["train", "outer"].into_iter().zip(hashes) {
            reference["folds"][id][name]["sha256"] = hash.clone().into();
        }
        let scores = plain["folds"][id]
            .as_object_mut()
            .and_then(|f| f.remove("weighted"))
            .context("missing weighted fold")?;
        check_weighted(&expected["folds"][id], &scores).with_context(|| format!("fold {id}"))?;
        folds.push(scores);
    }
    ensure!(
        plain == reference,
        "changed split, selection, model or unweighted scores"
    );
    weighted["folds"] = folds.into();
    Ok(weighted)
}
