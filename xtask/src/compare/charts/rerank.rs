//! Keep the two-stage comparison tied to the full-catalog reference.
use super::{Group, panel, scaled_panel};
use crate::{candidates::Study, install::sha256};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs::File, path::Path};

#[derive(Deserialize)]
struct ResultRow {
    method: String,
    network_rows: u64,
    buyers: u64,
    hits: u64,
    buyers_hit: u64,
    recall: f64,
    ndcg: f64,
    mrr: f64,
}

#[derive(Deserialize)]
struct Pairs {
    model_content_sha256: String,
    validation_sha256: String,
    comparison_sha256: String,
    neither: u64,
    only_50: u64,
    only_full: u64,
    both: u64,
    examples: [Example; 3],
}

#[derive(Deserialize)]
struct Example {
    shopper: usize,
    bought: usize,
    name: String,
    retrieved: Vec<usize>,
    ranked: std::collections::BTreeMap<String, Vec<usize>>,
}

#[derive(Deserialize)]
struct Evidence {
    revision: String,
    threads: u32,
    study: Study,
}

fn speed(
    data: &Path,
    compact: &Study,
    model: &str,
    rows: [&ResultRow; 3],
) -> Result<Vec<(&'static str, String)>> {
    let Evidence {
        revision,
        threads,
        study,
    } = serde_json::from_reader(File::open(data.join("native-rerank-speed.json"))?)?;
    ensure!(
        revision == "b0660df"
            && threads == 1
            && study.catalog_sha256 == compact.catalog_sha256
            && study.events_sha256 == compact.events_sha256
            && study.worker_sha256.len() == 64
            && study.results.len() == 3,
        "unexpected reranking worker or retail inputs"
    );
    let mut times = Vec::new();
    let mut peaks = Vec::new();
    let pools = [
        (Some(10), "Pool 10 · ten slots"),
        (Some(50), "Pool 50 · ten slots"),
        (None, "All 128 · ten slots"),
    ];
    let mut digests = BTreeSet::new();
    for ((group, row), (k, title)) in study.results.iter().zip(rows).zip(pools) {
        let r = &group.report;
        let v = &r["validation"];
        let score = &v["at_k"][0];
        let ids = r["ranking_sha256"]
            .as_str()
            .context("missing ranked scores digest")?;
        ensure!(
            r.get("pool") == Some(&json!(k))
                && r["model_content_sha256"] == model
                && r["batch_size"] == 128
                && r["products"] == 128
                && r["validation_days"] == json!([243, 304])
                && r["network_rows"] == row.network_rows
                && v["groups"] == 2920
                && v["skipped_zero_gain"] == 2920 - row.buyers
                && v["positive_rows"] == 9215
                && v["rows"]
                    == if k.is_some() {
                        rows[0].network_rows
                    } else {
                        29200
                    }
                && score["k"] == 10
                && score["hits"] == row.hits
                && score["groups_with_hit"] == row.buyers_hit
                && score["hit_rate"] == row.buyers_hit as f64 / row.buyers as f64
                && score["recall"] == row.recall
                && score["mrr"] == row.mrr
                && score["ndcg"] == row.ndcg
                && ids.len() == 64
                && ids.bytes().all(|c| c.is_ascii_hexdigit())
                && digests.insert(ids),
            "reranking trials differ from the validation study at {title}"
        );
        let mut time = Group {
            title,
            bars: vec![],
        };
        let mut peak = Group {
            title,
            bars: vec![],
        };
        for m in group.published_medians()? {
            let name = match m.method {
                "csv" => "CSV",
                "direct" => "Direct",
                "sparse" => "Sparse",
                _ => anyhow::bail!("unknown reranking method"),
            };
            time.bars.push((name, m.step_seconds * 1000.));
            peak.bars.push((
                name,
                m.peak_bytes.context("missing ranking RAM")? as f64 / 1_048_576.,
            ));
        }
        times.push(time);
        peaks.push(peak);
    }
    Ok(vec![
        (
            "rerank-time",
            panel(
                "Ranking time",
                "2,920 shoppers · ms · median of 3",
                false,
                2,
                &times,
            )?,
        ),
        (
            "rerank-ram",
            panel(
                "Ranking RAM",
                "Process peak · MiB · median of 3",
                false,
                2,
                &peaks,
            )?,
        ),
    ])
}

fn check_examples(examples: &[Example; 3]) -> Result<()> {
    let mut names = csv::Reader::from_path("examples/retail/catalog.csv")?;
    let names = names
        .deserialize::<(usize, String)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let mut labels = [const { BTreeSet::new() }; 3];
    for event in csv::Reader::from_path("examples/retail/events.csv")?.deserialize() {
        let (day, shopper, item): (usize, usize, usize) = event?;
        if (243..304).contains(&day)
            && let Some(i) = examples.iter().position(|e| e.shopper == shopper)
        {
            labels[i].insert(item);
        }
    }
    for (i, e) in examples.iter().enumerate() {
        ensure!(
            labels[i] == BTreeSet::from([e.bought])
                && names
                    .get(e.bought)
                    .is_some_and(|(id, name)| *id == e.bought && name == &e.name)
                && e.retrieved.len() <= 50
                && e.retrieved.iter().all(|&id| id < 128)
                && e.retrieved.iter().collect::<BTreeSet<_>>().len() == e.retrieved.len(),
            "inconsistent example for shopper {}",
            e.shopper
        );
        for (j, k) in [10, 50, 128].into_iter().enumerate() {
            let pool = &e.retrieved[..e.retrieved.len().min(k)];
            let shown = e
                .ranked
                .get(&k.to_string())
                .context("missing ranked list")?;
            let expected = [
                [false, true, true],
                [false, false, true],
                [true, true, false],
            ][i][j];
            ensure!(
                shown.len() == if k == 128 { 10 } else { pool.len().min(10) }
                    && shown.iter().collect::<BTreeSet<_>>().len() == shown.len()
                    && shown
                        .iter()
                        .all(|&id| id < 128 && (k == 128 || pool.contains(&id)))
                    && shown.contains(&e.bought) == expected,
                "invalid top 10 from {k} candidates for shopper {}",
                e.shopper
            );
        }
    }
    Ok(())
}

pub(super) fn figures(data: &Path, compact: &Study) -> Result<Vec<(&'static str, String)>> {
    let path = data.join("native-rerank.csv");
    let rows = csv::Reader::from_path(&path)?
        .deserialize::<ResultRow>()
        .collect::<csv::Result<Vec<_>>>()?;
    let [text, ten, fifty, full] = rows.as_slice() else {
        anyhow::bail!("expected four ranking methods")
    };
    let pairs: Pairs = serde_json::from_reader(File::open(data.join("native-rerank-pairs.json"))?)?;
    let reference: Value =
        serde_json::from_reader(File::open(data.join("native-retail-604eb12.json"))?)?;
    ensure!(
        pairs.model_content_sha256 == reference["content_sha256"]
            && pairs.validation_sha256 == reference["training"]["inputs"]["validation"]["sha256"]
            && pairs.comparison_sha256 == sha256(File::open(path)?)?
            && pairs.neither + pairs.only_50 + pairs.only_full + pairs.both == 1161
            && pairs.both + pairs.only_50 == fifty.buyers_hit
            && pairs.both + pairs.only_full == full.buyers_hit
            && text.network_rows == 0
            && full.network_rows == 373_760
            && text.hits == ten.hits
            && text.buyers_hit == ten.buyers_hit
            && text.recall == ten.recall,
        "mismatched two-stage study"
    );
    let baseline: Value =
        serde_json::from_reader(File::open(data.join("native-retail-shortlists.json"))?)?;
    for (row, method) in [(text, "content"), (full, "ranknet")] {
        let scores = &baseline["validation"][method]["at_k"][3];
        ensure!(
            scores["k"] == 10
                && scores["hits"] == row.hits
                && scores["groups_with_hit"] == row.buyers_hit
                && scores["recall"] == row.recall
                && scores["ndcg"] == row.ndcg
                && scores["mrr"] == row.mrr,
            "two-stage {method} reference differs from the retail study"
        );
    }
    for (row, pool) in [ten, fifty].into_iter().zip(&compact.results) {
        let v = &pool.report["validation"];
        ensure!(
            row.network_rows == pool.report["candidates"]["nonzero"]
                && row.hits <= v["purchases_found"].as_u64().context("missing hits")?
                && row.buyers_hit <= v["shoppers_with_hit"].as_u64().context("missing buyers")?
                && row.recall <= v["recall"].as_f64().context("missing recall")?,
            "reranking exceeded retrieval"
        );
    }
    check_examples(&pairs.examples)?;
    let mut scores = Group {
        title: "1,161 buyers · up to ten slots",
        bars: vec![],
    };
    let mut work = Group {
        title: "2,920 shoppers · up to ten slots",
        bars: vec![],
    };
    for (r, (name, title)) in rows.iter().zip([
        ("Text only", "Text"),
        ("RankNet · 10", "Pool 10"),
        ("RankNet · 50", "Pool 50"),
        ("RankNet · all", "All 128"),
    ]) {
        ensure!(
            r.method == name
                && r.buyers == 1161
                && r.buyers_hit <= r.buyers
                && (r.buyers_hit..=(10 * r.buyers_hit).min(9215)).contains(&r.hits)
                && [r.recall, r.ndcg, r.mrr]
                    .iter()
                    .all(|v| (0. ..=r.buyers_hit as f64 / r.buyers as f64).contains(v)),
            "invalid reranking scores for {name}"
        );
        scores.bars.push((title, r.ndcg));
        work.bars.push((title, r.network_rows as f64));
    }
    let mut figures = vec![
        (
            "rerank-ndcg",
            scaled_panel(
                "NDCG@10",
                "Validation · reward early matches",
                true,
                4,
                &[scores],
                1.,
            )?,
        ),
        (
            "rerank-rows",
            panel(
                "Network rows",
                "Validation · products scored by RankNet",
                false,
                0,
                &[work],
            )?,
        ),
    ];
    figures.extend(speed(
        data,
        compact,
        &pairs.model_content_sha256,
        [ten, fifty, full],
    )?);
    Ok(figures)
}
