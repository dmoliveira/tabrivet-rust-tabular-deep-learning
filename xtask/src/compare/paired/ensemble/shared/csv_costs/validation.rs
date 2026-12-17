//! Rebuild the teaching examples from unrepeated validation rows. The
//! timed workloads never need a label from a held-out file.
use super::{Dataset, exports};
use crate::compare::paired::binary;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Default)]
pub(in crate::compare) struct DigitLists {
    pub ranked: Vec<[(usize, f64); 10]>,
    pub hits: [usize; 10],
    pub images: Vec<Value>,
    pub full_bytes: usize,
}

#[derive(Default)]
pub(super) struct Examples {
    pub report: Value,
    pub digits: DigitLists,
}

impl Examples {
    pub(super) fn add(
        &mut self,
        d: Dataset,
        raw: &[u8],
        y: &[f32],
        csvs: &super::super::Csvs,
    ) -> Result<()> {
        let parse = |name: &str| exports::predictions(&csvs[name], y.len(), d.classes());
        let members = [parse("S")?, parse("I7")?, parse("I123")?];
        let mean = exports::mean_predictions(d.classes(), &members);
        ensure!(mean == parse("I")?, "wrong validation probability mean");
        self.report[d.key()] = match d {
            Dataset::Spam => queues(raw, y, &mean, &members[0])?,
            Dataset::Digits => {
                self.digits.full_bytes = csvs["I"].len();
                self.digits.collect(raw, y, &mean, &members)?
            }
            Dataset::Airfoil => anyhow::bail!("expected a classifier"),
        };
        Ok(())
    }
}

impl DigitLists {
    // One sort serves both the original two-choice report and the manual's
    // longer lists. Keep the first image and every miss at rank one.
    fn collect(
        &mut self,
        raw: &[u8],
        y: &[f32],
        mean: &[f64],
        members: &[Vec<f64>; 3],
    ) -> Result<Value> {
        let mut sample = Value::Null;
        let mut reader = csv::Reader::from_reader(raw);
        let mut records = reader.records();
        for (i, (&label, row)) in y.iter().zip(mean.as_chunks::<11>().0).enumerate() {
            let record = records.next().context("missing digit image")??;
            let actual = label as usize;
            let p = &row[1..];
            let mut order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
            order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            ensure!(order[0] == row[0] as usize && actual < 10);
            let ranked = order.map(|id| (id, p[id]));
            self.ranked.push(ranked);
            for (k, count) in self.hits.iter_mut().enumerate() {
                *count += usize::from(order[..=k].contains(&actual));
            }
            if i + 1 == 64 {
                sample = json!({"row":i+1, "actual":actual, "first":ranked[0],"second":ranked[1]});
            }
            if i == 0 || order[0] != actual {
                let pixels = record
                    .iter()
                    .take(64)
                    .map(str::parse::<u8>)
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(pixels.len() == 64 && pixels.iter().all(|&x| x <= 16));
                let winners = members.each_ref().map(|v| v[i * 11] as usize);
                self.images
                    .push(json!({"row":i+1,"actual":actual,"pixels":pixels,
                    "winners":winners,"ranked":ranked}));
            }
        }
        ensure!(records.next().is_none() && self.hits[9] == y.len() && !sample.is_null());
        Ok(json!({"rows":y.len(),"hits":&self.hits[..2],"example":sample}))
    }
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
