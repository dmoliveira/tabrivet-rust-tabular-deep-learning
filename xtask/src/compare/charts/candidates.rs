//! Match the catalog, list sizes and validation populations before comparing
//! the three ways to compute the same positive cosine scores.
use super::{Group, panel};
use crate::{candidates::Study, install::sha256};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Evidence {
    revision: String,
    threads: u32,
    studies: [Study; 2],
}

pub(super) fn count(v: &Value) -> Result<u64> {
    v.as_u64().context("missing candidate count")
}

pub(super) fn matrix(m: &Value, rows: u64, columns: u64) -> Result<()> {
    let n = count(&m["nonzero"])?;
    let cells = rows * columns;
    ensure!(
        m["rows"] == rows
            && m["columns"] == columns
            && n <= cells
            && m["dense_bytes"] == 4 * cells
            && m["sparse_bytes"] == 8 * (rows + 1 + n)
            && m["density"].as_f64() == Some(n as f64 / cells as f64),
        "invalid candidate matrix {rows} × {columns}"
    );
    Ok(())
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let Evidence {
        revision,
        threads,
        studies: [small, large],
    } = serde_json::from_reader(File::open(data.join("native-candidates.json"))?)?;
    ensure!(
        revision == "ece3157"
            && threads == 1
            && small.worker_sha256 == large.worker_sha256
            && small.worker_sha256.len() == 64
            && small.catalog_sha256 == sha256(File::open("examples/retail/catalog.csv")?)?
            && small.events_sha256 == sha256(File::open("examples/retail/events.csv")?)?
            && large.catalog_sha256
                == "3812cab97d025bea1dbd771266adb215d69fde731142128fbd909a821bbee7c8"
            && large.events_sha256
                == "3dfbd477f43d5efba1730a7d7919666ee1da7ac261553dc34214c3b054d3649a",
        "unexpected candidate inputs or different workers"
    );
    let mut times = Vec::new();
    let mut peaks = Vec::new();
    for (study, items, words, shoppers, eligible, purchases, titles) in [
        (
            &small,
            128,
            233,
            2920,
            1161,
            9215,
            ["128 items · top 10", "128 items · top 50"],
        ),
        (
            &large,
            2877,
            1808,
            3138,
            1290,
            33459,
            ["2,877 items · top 10", "2,877 items · top 50"],
        ),
    ] {
        ensure!(study.results.len() == 2, "expected two list sizes");
        let first = &study.results[0].report;
        for ((result, title), k) in study.results.iter().zip(titles).zip([10, 50]) {
            let r = &result.report;
            matrix(&r["items"], items, words)?;
            matrix(&r["history"], shoppers, items)?;
            matrix(&r["profiles"], shoppers, words)?;
            matrix(&r["candidates"], shoppers, items)?;
            let v = &r["validation"];
            let previous = &first["validation"];
            let hits = count(&v["shoppers_with_hit"])?;
            let found = count(&v["purchases_found"])?;
            let returned = count(&r["candidates"]["nonzero"])?;
            let shorter = count(&v["lists_shorter_than_k"])?;
            let recall = v["recall"].as_f64().context("missing recall")?;
            ensure!(
                r["top_k"] == k
                    && r["validation_days"] == json!([243, 304])
                    && ["history", "items", "profiles", "first_shopper"]
                        .iter()
                        .all(|&key| first[key] == r[key])
                    && v["eligible_shoppers"] == eligible
                    && v["unique_purchases"] == purchases
                    && shorter <= shoppers
                    && ((shoppers - shorter) * k..=shoppers * k - shorter).contains(&returned)
                    && (count(&previous["shoppers_with_hit"])?..=eligible).contains(&hits)
                    && (count(&previous["purchases_found"])?..=purchases.min(returned))
                        .contains(&found)
                    && (hits..=k * hits).contains(&found)
                    && v["hit_rate"].as_f64() == Some(hits as f64 / eligible as f64)
                    && (previous["recall"]
                        .as_f64()
                        .context("missing top-10 recall")?
                        ..=hits as f64 / eligible as f64)
                        .contains(&recall)
                    && recall > 0.
                    && (count(&previous["distinct_items_returned"])?..=items)
                        .contains(&count(&v["distinct_items_returned"])?)
                    && v["shortlist_sha256"]
                        .as_str()
                        .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())),
                "inconsistent top-{k} counts over {items} products"
            );
            let mut time = Group {
                title,
                bars: vec![],
            };
            let mut peak = Group {
                title,
                bars: vec![],
            };
            let medians = result.published_medians()?;
            ensure!(medians.len() == 3, "expected three search methods");
            for m in medians {
                let name = match m.method {
                    "dense" => "Dense",
                    "stream" => "Stream",
                    "sparse" => "CSR",
                    _ => anyhow::bail!("unknown candidate method"),
                };
                time.bars.push((name, m.step_seconds * 1000.));
                peak.bars.push((
                    name,
                    m.peak_bytes.context("missing candidate RAM")? as f64 / 1_048_576.,
                ));
            }
            times.push(time);
            peaks.push(peak);
        }
    }
    let mut figures = vec![
        (
            "candidates-time",
            panel(
                "Retrieval time",
                "All shoppers · ms · median of 3",
                false,
                2,
                &times,
            )?,
        ),
        (
            "candidates-ram",
            panel(
                "Retrieval RAM",
                "Process peak · MiB · median of 3",
                false,
                2,
                &peaks,
            )?,
        ),
    ];
    figures.extend(super::rerank::figures(data, &small)?);
    figures.extend(super::related::figures(data, [&small, &large], write)?);
    figures.extend(super::hybrid::figures(data, [&small, &large], write)?);
    Ok(figures)
}
