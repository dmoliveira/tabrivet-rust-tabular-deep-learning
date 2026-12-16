//! Rebuild the two summaries from actual out-of-fold CSV exports.
//! Complete groups are sorted here, independently of the SDK's heap.
use super::{K, Table};
use crate::compare::{fixtures, paired::ranking::dcg};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use serde_json::{Value, json};

const CLASS: [&str; 3] = ["log_loss", "accuracy", "macro_f1"];
const RANK: [&str; 2] = ["ndcg_at_10", "mrr_at_10"];

pub(super) fn fields(name: &str) -> &'static [&'static str] {
    if name == "motion" { &CLASS } else { &RANK }
}

pub(super) fn target(name: &str) -> &'static str {
    match name {
        "cars" => "grade",
        "restaurants" => "rating",
        "motion" => "activity",
        _ => unreachable!("fixed comparison"),
    }
}

pub(super) fn mean(name: &str, rows: &[Value]) -> Result<Value> {
    ensure!(!rows.is_empty());
    let mut out = json!({});
    for &k in fields(name) {
        let mut sum = 0.;
        for row in rows {
            sum += row[k].as_f64().context("missing score")?;
        }
        out[k] = (sum / rows.len() as f64).into();
    }
    Ok(out)
}

pub(super) fn check(want: &Value, actual: &Value) -> Result<()> {
    let expected = want.as_object().context("expected metric fields")?;
    ensure!(
        actual
            .as_object()
            .is_some_and(|m| m.len() == expected.len()),
        "wrong metric set"
    );
    for (key, value) in expected {
        let got = actual.get(key).with_context(|| format!("missing {key}"))?;
        let pass = if value.is_f64() {
            got.as_f64()
                .is_some_and(|x| (value.as_f64().unwrap() - x).abs() <= 1e-12)
        } else {
            got == value
        };
        ensure!(pass, "{key}: expected {value}, got {got}");
    }
    Ok(())
}

fn rank(rows: &[&StringRecord], target: usize, scores: &[f64]) -> Result<Value> {
    ensure!(rows.len() == scores.len() && scores.iter().all(|s| s.is_finite()));
    let (mut groups, mut skipped, mut ndcg, mut rr) = (0, 0, 0., 0.);
    let mut offset = 0;
    for group in rows.chunk_by(|a, b| a[0] == b[0]) {
        let len = group.len();
        groups += 1;
        let mut list = group
            .iter()
            .zip(&scores[offset..offset + len])
            .map(|(r, &score)| Ok((r[target].parse::<u8>()?, score)))
            .collect::<Result<Vec<_>>>()?;
        offset += len;
        let mut grades = list.iter().map(|r| r.0).collect::<Vec<_>>();
        grades.sort_unstable_by(|a, b| b.cmp(a));
        let ideal = dcg(grades.into_iter());
        if ideal == 0. {
            skipped += 1;
            continue;
        }
        list.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        ndcg += (dcg(list.iter().map(|r| r.0)) / ideal).min(1.);
        if let Some(p) = list.iter().take(10).position(|r| r.0 > 0) {
            rr += 1. / (p + 1) as f64;
        }
    }
    let n = (groups - skipped) as f64;
    ensure!(n > 0.);
    Ok(
        json!({"kind":"ranking","rows":rows.len(),"groups":groups,"skipped_zero_gain":skipped,
        "ndcg_at_10":ndcg/n,"mrr_at_10":rr/n}),
    )
}

pub(super) fn verify(
    name: &str,
    table: &Table,
    predictions: &[Vec<f64>],
    report: &Value,
) -> Result<()> {
    let target = target(name);
    let col = table
        .header
        .iter()
        .position(|x| x == target)
        .context("target")?;
    let score = |rows: &[&StringRecord], values: &[f64]| -> Result<Value> {
        if name != "motion" {
            return rank(rows, col, values);
        }
        let labels = rows
            .iter()
            .map(|r| r[col].parse::<f32>())
            .collect::<Result<Vec<_>, _>>()?;
        let mut stats = fixtures::score(&labels, values, 6)?;
        ensure!(
            labels
                .iter()
                .zip(values.as_chunks::<7>().0)
                .all(|(&y, p)| p[1 + y as usize] > f64::EPSILON),
            "export floor would hide the logit loss"
        );
        stats["kind"] = "classification".into();
        stats["rows"] = labels.len().into();
        Ok(stats)
    };
    ensure!(predictions.len() == K);
    let mut folds = vec![];
    let mut all_rows = vec![];
    let mut all_values = vec![];
    for (fold, values) in predictions.iter().enumerate() {
        let rows = table
            .rows
            .iter()
            .zip(&table.grouped)
            .filter_map(|(r, &id)| (id == fold).then_some(r))
            .collect::<Vec<_>>();
        let computed = score(&rows, values)?;
        check(&computed, &report["folds"][fold]["metrics"])
            .with_context(|| format!("fold {fold}"))?;
        folds.push(computed);
        all_rows.extend(rows);
        all_values.extend_from_slice(values);
    }
    ensure!(all_rows.len() == table.rows.len());
    let mut combined = score(&all_rows, &all_values)?;
    check(&combined, &report["pooled"]).context("pooled metrics")?;
    let equal = mean(name, &folds)?;
    for &field in fields(name) {
        combined[field] = equal[field].clone();
    }
    check(&combined, &report["equal_fold"]).context("equal-fold metrics")
}

#[test]
fn tied_scores_keep_csv_order_even_across_the_cutoff() {
    let mut rows = vec![StringRecord::from(vec!["a", "0"]); 10];
    rows.push(StringRecord::from(vec!["a", "1"]));
    rows.push(StringRecord::from(vec!["b", "0"]));
    let mut scores = vec![-0.; 12];
    scores[10] = 0.;
    let score = |rows: &[StringRecord]| rank(&rows.iter().collect::<Vec<_>>(), 1, &scores).unwrap();
    let miss = score(&rows);
    assert_eq!(miss["skipped_zero_gain"], 1);
    assert_eq!(miss["ndcg_at_10"], 0.);
    assert_eq!(miss["mrr_at_10"], 0.);
    rows.swap(9, 10);
    let hit = score(&rows);
    assert_eq!(hit["ndcg_at_10"], 1. / 11f64.log2());
    assert_eq!(hit["mrr_at_10"], 0.1);
}
