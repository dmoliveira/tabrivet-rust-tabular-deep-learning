//! Extract the same owned buffers twice, with one immutable event index.
#[path = "../../../examples/retail/checksum.rs"]
mod checksum;
mod reference;

use super::{DIGEST, Inputs, controls, probe, rows};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::hint::black_box;
use tabrivet::{baskets::PurchaseLog, features::Tfidf, matrix::CsrMatrix};

const PROTOCOL: &[u8] = include_bytes!("../../purchase-window-protocol.md");
type Output = (Vec<u64>, CsrMatrix, Option<CsrMatrix>);

fn check((ids, history, labels): &Output, report: &Value) -> Result<Value> {
    let mut hash = Sha256::new();
    ensure!(ids.len() == history.shape().0 && ids.windows(2).all(|w| w[0] < w[1]));
    for (i, &id) in ids.iter().enumerate() {
        rows::record(&mut hash, id, history.row(i)?);
    }
    let mut answers = json!({
        "ids_counts_sha256":hex::encode(hash.finalize()),
        "history_sha256":checksum::digest(history, None)?,
    });
    ensure!(
        json!(history.summary()) == report["history"]
            && answers["history_sha256"] == report["history_sha256"]
    );
    if let Some(labels) = labels {
        answers["labels_sha256"] = json!(checksum::digest(labels, None)?);
        answers["window_sha256"] = json!(checksum::digest(history, Some((ids, labels)))?);
        ensure!(
            json!(labels.summary()) == report["labels"]
                && answers["labels_sha256"] == report["labels_sha256"]
                && answers["window_sha256"] == report["window_sha256"]
        );
    }
    Ok(answers)
}

fn pair(log: &PurchaseLog, report: &Value, labeled: bool) -> Result<Value> {
    let [start, end]: [u32; 2] = serde_json::from_value(report["days"].clone())?;
    let snapshot = || -> Result<Output> {
        let (past, labels) = if labeled {
            let (past, labels) = log.window(start..end)?;
            (past, Some(labels))
        } else {
            (log.before(start)?, None)
        };
        let (ids, history) = past.into_history();
        Ok((ids, history, labels))
    };
    let sales = log.purchases();
    let events = |budget| -> Result<Output> {
        if labeled {
            let w = sales.window(start..end, budget)?;
            Ok((w.shoppers, w.history, Some(w.labels)))
        } else {
            let (ids, history) = sales.counts_before(start, budget)?;
            Ok((ids, history, None))
        }
    };
    let h = &report["history"];
    let number = |v: &Value| v.as_u64().context("missing reference size");
    let mut bytes = 8 * number(&h["rows"])? + number(&h["sparse_bytes"])?;
    if labeled {
        bytes += number(&report["labels"]["sparse_bytes"])?;
    }
    let logical = usize::try_from(bytes)?;
    let verify = |output: &Output| check(output, report);
    let probes = [
        probe("snapshot", logical, snapshot, verify)?,
        probe("events", logical, || events(rows::BUDGET), verify)?,
    ];
    ensure!(probes[0]["answers"] == probes[1]["answers"]);
    // Outside both probes, compare every row at the exact joint limit.
    ensure!(events(logical - 1).is_err() && events(logical)? == snapshot()?);
    Ok(json!({
        "kind":if labeled {"window"} else {"counts"},
        "logical_bytes":logical,"probes":probes,
    }))
}

pub(super) fn study(inputs: &Inputs) -> Result<Value> {
    let names = &inputs.retail.names;
    let reference = reference::all(names.len())?;
    let text = Tfidf::fit(names, 16_384)?.transform(names)?;
    let log = PurchaseLog::from_sparse(text, inputs.retail.events.iter().copied())?;
    ensure!(log.purchases().storage_bytes() == inputs.event_bytes);
    controls(&inputs.retail.events)?;
    let mut cases = Vec::new();
    for report in reference {
        let counts = pair(&log, &report, false)?;
        let window = pair(&log, &report, true)?;
        ensure!(
            counts["probes"][0]["answers"]["ids_counts_sha256"]
                == window["probes"][0]["answers"]["ids_counts_sha256"]
        );
        cases.push(json!({"days":report["days"],"pairs":[counts,window]}));
    }
    black_box((&log, inputs));
    Ok(json!({
        "protocol_sha256":hex::encode(Sha256::digest(PROTOCOL)),
        "anchors_sha256":DIGEST,"archives_sha256":reference::ARCHIVES,
        "products":names.len(),"budget_bytes":rows::BUDGET,"cases":cases
    }))
}
