//! Compare retrieval rules on the same shoppers. Rebuild the small graph
//! independently from distinct buyer sets for the interactive lesson.
use super::{
    Group,
    candidates::{count, matrix},
    panel, scaled_panel,
};
use crate::candidates::Study;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::Path};

#[derive(Deserialize)]
struct Evidence {
    revision: String,
    threads: usize,
    studies: [Study; 2],
    compact_rerank: [Value; 2],
}

fn explorer(data: &Evidence, write: bool) -> Result<()> {
    let mut names = vec![];
    for record in csv::Reader::from_path("examples/retail/catalog.csv")?.deserialize() {
        let (id, name): (usize, String) = record?;
        ensure!(id == names.len(), "catalog order");
        names.push(name);
    }
    let mut buyers = vec![BTreeSet::new(); names.len()];
    for event in csv::Reader::from_path("examples/retail/events.csv")?.deserialize() {
        let (day, shopper, item): (u32, u64, usize) = event?;
        if day < 243 {
            buyers[item].insert(shopper);
        }
    }
    // Store the lower triangle only. Each diagonal is the product's support.
    let shared: Vec<Vec<_>> = buyers
        .iter()
        .enumerate()
        .map(|(i, left)| {
            buyers[..=i]
                .iter()
                .map(|right| left.intersection(right).count())
                .collect()
        })
        .collect();
    let mut hashes = [Sha256::new(), Sha256::new()];
    for (i, left) in buyers.iter().enumerate() {
        let mut row = vec![];
        for (j, right) in buyers.iter().enumerate() {
            let n = shared[i.max(j)][i.min(j)];
            if i != j && n > 0 {
                let score = n as f32 / ((left.len() * right.len()) as f32).sqrt();
                row.push((j, score));
            }
        }
        row.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (index, k) in [10, 50].into_iter().enumerate() {
            let report = &data.studies[0].results[index].report;
            for sample in [&report["example"], &data.compact_rerank[index]["example"]] {
                if sample["item"] == i {
                    let closest: Vec<_> = row
                        .iter()
                        .take(3)
                        .map(|&(j, score)| json!({"item": j, "name": names[j], "cosine": score}))
                        .collect();
                    ensure!(
                        sample["name"] == names[i] && sample["closest"] == json!(closest),
                        "wrong neighbors for item {i}"
                    );
                }
            }
            let mut top: Vec<_> = row.iter().take(k).copied().collect();
            top.sort_unstable_by_key(|x| x.0);
            let h = &mut hashes[index];
            h.update((top.len() as u32).to_le_bytes());
            for (id, score) in top {
                h.update((id as u32).to_le_bytes());
                h.update(score.to_le_bytes());
            }
        }
    }
    for (h, result) in hashes.into_iter().zip(&data.studies[0].results) {
        ensure!(
            result.report["graph_sha256"] == hex::encode(h.finalize()),
            "buyer intersections differ from the benchmark"
        );
    }
    let path = "design/shared-buyers.json";
    let counts = format!("{}\n", json!({"names": names, "shared": shared}));
    ensure!(!counts.contains("--"), "unsafe HTML comment");
    if write {
        fs::write(path, counts)?;
    } else {
        ensure!(
            fs::read_to_string(path)? == counts,
            "stale {path}: run cargo xtask charts --write"
        );
    }
    Ok(())
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64().context("missing graph measurement")
}

fn validate(v: &Value, text: &Value, cutoffs: &[u64]) -> Result<()> {
    let buyers = count(&text["validation"]["eligible_shoppers"])?;
    let customers = count(&text["history"]["rows"])?;
    let purchases = count(&text["validation"]["unique_purchases"])?;
    ranking(v, customers, buyers, purchases, cutoffs)
}

pub(super) fn ranking(
    v: &Value,
    customers: u64,
    buyers: u64,
    purchases: u64,
    cutoffs: &[u64],
) -> Result<()> {
    ensure!(
        (1..=customers).contains(&buyers) && buyers <= purchases,
        "invalid buyer count"
    );
    let scores = v["at_k"].as_array().context("missing graph cutoffs")?;
    ensure!(
        v["groups"] == customers
            && v["skipped_zero_gain"] == customers - buyers
            && v["positive_rows"] == purchases
            && scores.len() == cutoffs.len()
            && v["mrr_at_10"] == scores[0]["mrr"]
            && v["ndcg_at_10"] == scores[0]["ndcg"],
        "different validation populations"
    );
    for (s, &k) in scores.iter().zip(cutoffs) {
        let reached = count(&s["groups_with_hit"])?;
        let hits = count(&s["hits"])?;
        let shown = count(&s["returned"])?;
        let rate = reached as f64 / buyers as f64;
        ensure!(
            s["k"] == k
                && reached <= buyers
                && (reached..=shown.min(purchases)).contains(&hits)
                && hits <= reached * k
                && shown <= (buyers * k).min(count(&v["rows"])?)
                && s["hit_rate"] == rate
                && ["recall", "precision", "ndcg", "mrr"]
                    .iter()
                    .all(|&key| s[key].as_f64().is_some_and(|x| (0.0..=rate).contains(&x))),
            "inconsistent graph metrics at {k}"
        );
    }
    Ok(())
}

fn groups(title: &'static str) -> [Group; 2] {
    std::array::from_fn(|_| Group {
        title,
        bars: vec![],
    })
}

fn window(record: &Value, study: &Study, title: &'static str) -> Result<[Group; 2]> {
    let report = &record["report"];
    let first = &study.results[0].report;
    matrix(
        &report["labels"],
        count(&first["history"]["rows"])?,
        count(&first["history"]["columns"])?,
    )?;
    let trials = record["trials"]
        .as_array()
        .context("missing window trials")?;
    ensure!(
        record["catalog_sha256"] == study.catalog_sha256
            && record["events_sha256"] == study.events_sha256
            && report["history"] == first["history"]
            && report["labels"]["nonzero"] == first["validation"]["positive_rows"]
            && report["sha256"].as_str().is_some_and(|s| s.len() == 64)
            && trials.len() == 10,
        "inconsistent history inputs or output"
    );
    let [mut time, mut ram] = groups(title);
    for (offset, (version, name)) in [("before", "Before"), ("after", "Deferred")]
        .into_iter()
        .enumerate()
    {
        let mut seconds = vec![];
        let mut bytes = vec![];
        for (round, pair) in trials.as_chunks::<2>().0.iter().enumerate() {
            let t = &pair[(round + offset) % 2];
            let step = number(&t["window_seconds"])?;
            let peak = count(&t["peak_at_exit_bytes"])?;
            ensure!(
                t["version"] == version
                    && t["round"] == round + 1
                    && step > 0.
                    && step <= number(&t["wall_seconds"])?
                    && peak >= count(&t["peak_rss_bytes"])?
                    && peak > 0,
                "invalid history trial"
            );
            seconds.push(step);
            bytes.push(peak);
        }
        seconds.sort_unstable_by(f64::total_cmp);
        bytes.sort_unstable();
        time.bars.push((name, seconds[2] * 1000.));
        ram.bars.push((name, bytes[2] as f64 / 1_048_576.));
    }
    Ok([time, ram])
}

pub(super) fn figures(
    data: &Path,
    text: [&Study; 2],
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let graphs: Evidence =
        serde_json::from_reader(fs::File::open(data.join("native-related.json"))?)?;
    let windows: Value = serde_json::from_reader(fs::File::open(data.join("native-window.json"))?)?;
    let model: Value =
        serde_json::from_reader(fs::File::open(data.join("native-retail-604eb12.json"))?)?;
    ensure!(
        graphs.revision == "853cff3"
            && graphs.threads == 1
            && graphs.studies[0].worker_sha256 == graphs.studies[1].worker_sha256
            && graphs.studies[0].worker_sha256.len() == 64
            && windows["before_revision"] == "02003e2"
            && windows["deferred_in"] == "ed1361f"
            && windows["threads"] == 1,
        "wrong graph or window study"
    );
    let mut times = vec![];
    let mut peaks = vec![];
    let mut history = vec![];
    let mut memory = vec![];
    let mut recalls = vec![];
    let mut rates = vec![];
    for (i, (graph, text)) in graphs.studies.iter().zip(text).enumerate() {
        let (catalog, builds, sizes) = [
            (
                "128 products",
                ["128 products · 10 links", "128 products · 50 links"],
                ["128 products · top 10", "128 products · top 50"],
            ),
            (
                "2,877 products",
                ["2,877 products · 10 links", "2,877 products · 50 links"],
                ["2,877 products · top 10", "2,877 products · top 50"],
            ),
        ][i];
        ensure!(
            graph.catalog_sha256 == text.catalog_sha256
                && graph.events_sha256 == text.events_sha256
                && graph.results.len() == 2,
            "unmatched catalogs"
        );
        let reference = &text.results[0].report;
        let items = count(&reference["history"]["columns"])?;
        let shoppers = count(&reference["history"]["rows"])?;
        let [time, ram] = window(&windows["study"]["results"][i], graph, catalog)?;
        history.push(time);
        memory.push(ram);
        for (j, result) in graph.results.iter().enumerate() {
            let r = &result.report;
            let k = [10, 50][j];
            matrix(&r["graph"], items, items)?;
            matrix(&r["candidates"], shoppers, items)?;
            let v = &r["validation"];
            let pool = &v["at_k"][1];
            let ten = &v["at_k"][0];
            validate(v, reference, &[10, 50])?;
            ensure!(
                r["history"] == reference["history"]
                    && r["validation_days"] == reference["validation_days"]
                    && r["neighbors"] == k
                    && r["min_shared"] == 1
                    && r["pool"] == 50
                    && count(&r["graph"]["nonzero"])? <= k * items
                    && count(&v["rows"])? <= 50 * shoppers
                    && v["rows"] == r["candidates"]["nonzero"]
                    && count(&ten["hits"])? <= count(&pool["hits"])?
                    && number(&ten["recall"])? <= number(&pool["recall"])?
                    && number(&ten["hit_rate"])? <= number(&pool["hit_rate"])?
                    && ["graph_sha256", "candidates_sha256"].iter().all(|&key| {
                        r[key].as_str().is_some_and(|s| {
                            s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
                        })
                    }),
                "inconsistent {catalog} graph with {k} neighbors"
            );
            if i == 0 {
                let row = &graphs.compact_rerank[j];
                let rank = &row["ranking"];
                validate(&rank["validation"], reference, &[10])?;
                let s = &rank["validation"]["at_k"][0];
                ensure!(
                    ["graph_sha256", "candidates_sha256", "neighbors"]
                        .iter()
                        .all(|&key| row[key] == r[key])
                        && rank["model_content_sha256"] == model["content_sha256"]
                        && row["example"]["item"] == 82
                        && rank["validation"]["rows"] == shoppers * 10
                        && s["returned"] == ten["returned"]
                        && count(&s["hits"])? <= count(&pool["hits"])?
                        && number(&s["recall"])? <= number(&pool["recall"])?
                        && number(&s["hit_rate"])? <= number(&pool["hit_rate"])?,
                    "graph reranking exceeded retrieval or changed model"
                );
            }
            let [mut time, mut ram] = groups(builds[j]);
            let medians = result.published_medians()?;
            ensure!(medians.len() == 2, "expected two graph methods");
            for m in medians {
                let label = if m.method == "dense" { "Dense" } else { "CSR" };
                time.bars.push((label, m.step_seconds * 1000.));
                ram.bars.push((
                    label,
                    m.peak_bytes.context("missing graph RAM")? as f64 / 1_048_576.,
                ));
            }
            times.push(time);
            peaks.push(ram);
        }
        for (j, title) in sizes.into_iter().enumerate() {
            let [mut recall, mut rate] = groups(title);
            for (name, s) in [
                ("Text", &text.results[j].report["validation"]),
                (
                    "10 links",
                    &graph.results[0].report["validation"]["at_k"][j],
                ),
                (
                    "50 links",
                    &graph.results[1].report["validation"]["at_k"][j],
                ),
            ] {
                recall.bars.push((name, number(&s["recall"])? * 100.));
                rate.bars.push((name, number(&s["hit_rate"])? * 100.));
            }
            recalls.push(recall);
            rates.push(rate);
        }
    }
    explorer(&graphs, write)?;
    Ok(vec![
        (
            "related-recall",
            scaled_panel(
                "Recall",
                "Validation · mean share found (%)",
                true,
                2,
                &recalls,
                100.,
            )?,
        ),
        (
            "related-hits",
            scaled_panel(
                "Hit rate",
                "Validation · buyers with a match (%)",
                true,
                2,
                &rates,
                100.,
            )?,
        ),
        (
            "related-time",
            panel(
                "Graph time",
                "Build neighbors · ms · median of 5",
                false,
                2,
                &times,
            )?,
        ),
        (
            "related-ram",
            panel(
                "Graph RAM",
                "Process peak · MiB · median of 5",
                false,
                2,
                &peaks,
            )?,
        ),
        (
            "window-time",
            panel(
                "Window time",
                "History and labels · ms · median of 5",
                false,
                2,
                &history,
            )?,
        ),
        (
            "window-ram",
            panel(
                "Window RAM",
                "Process peak · MiB · median of 5",
                false,
                2,
                &memory,
            )?,
        ),
    ])
}
