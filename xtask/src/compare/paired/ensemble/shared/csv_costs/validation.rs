//! Rebuild the teaching examples from unrepeated validation rows. The
//! timed workloads never need a label from a held-out file.
use super::{Dataset, exports};
use crate::compare::paired::binary;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(super) fn example(
    d: Dataset,
    raw: &[u8],
    y: &[f32],
    csvs: &super::super::Csvs,
) -> Result<Value> {
    let parse = |name: &str| exports::predictions(&csvs[name], y.len(), d.classes());
    let members = [parse("S")?, parse("I7")?, parse("I123")?];
    let mean = exports::mean_predictions(d.classes(), &members);
    ensure!(mean == parse("I")?, "wrong validation probability mean");
    if d == Dataset::Spam {
        return queues(raw, y, &mean, &members[0]);
    }
    let mut hits = [0; 2];
    let mut sample = Value::Null;
    for (i, (&label, row)) in y.iter().zip(mean.as_chunks::<11>().0).enumerate() {
        let p = &row[1..];
        let mut order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
        for (k, count) in hits.iter_mut().enumerate() {
            *count += usize::from(order[..=k].contains(&(label as usize)));
        }
        if i + 1 == 64 {
            let [a, b, ..] = order;
            sample = json!({"row":i+1, "actual":label as usize,
                "first":[a,p[a]],"second":[b,p[b]]});
        }
    }
    Ok(json!({"rows":y.len(),"hits":hits,"example":sample}))
}

fn queues(raw: &[u8], y: &[f32], mean: &[f64], first: &[f64]) -> Result<Value> {
    let mut reader = csv::Reader::from_reader(raw);
    let col = reader
        .headers()?
        .iter()
        .position(|k| k == "word_freq_make")
        .context("group column")?;
    let mut groups = BTreeMap::<String, Vec<_>>::new();
    let mut pooled = Vec::with_capacity(y.len());
    for (i, row) in reader.records().enumerate() {
        let item = (mean[3 * i + 2], y[i] as usize);
        groups.entry(row?[col].to_owned()).or_default().push(item);
        pooled.push(item);
    }
    let together = binary::review(pooled);
    let mut separate = Vec::with_capacity(100);
    let n = groups.len();
    let queues: Vec<_> = groups.into_values().map(binary::review).collect();
    for k in 0..100 {
        let mut total = binary::Budget {
            reviewed: 0,
            min: 0,
            max: 0,
            mean: 0.,
        };
        let mut active = 0;
        for q in &queues {
            let b = &q.budgets[k];
            total.reviewed += b.reviewed;
            total.min += b.min;
            total.max += b.max;
            total.mean += b.mean;
            active += usize::from(b.reviewed > 0);
        }
        separate.push(json!({"active":active,"total":total}));
    }
    // A comparison of row identities only makes sense at a clear boundary.
    let k = together.budgets[9].reviewed;
    let order = |p: &[f64]| -> Result<_> {
        let mut rows: Vec<_> = p
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(|(i, r)| (i + 1, r[2]))
            .collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        ensure!(rows[k - 1].1 > rows[k].1);
        Ok(rows)
    };
    let old = order(first)?;
    let new = order(mean)?;
    let hits = |rows: &[(usize, f64)]| rows[..k].iter().filter(|r| y[r.0 - 1] == 1.).count();
    let shared = new[..k]
        .iter()
        .filter(|r| old[..k].iter().any(|s| r.0 == s.0))
        .count();
    Ok(
        json!({"pooled":together, "groups":n, "separate":separate, "at_10":{
        "common":shared, "seed_hits":hits(&old), "mean_hits":hits(&new),
        "last":new[k-1], "next":new[k]}}),
    )
}
