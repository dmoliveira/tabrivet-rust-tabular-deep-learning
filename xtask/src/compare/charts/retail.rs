//! Validate the retail study's paired fits and denominators before drawing it.
use super::{Group, panel, scaled_panel};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs::File, path::Path};

fn number(value: &Value) -> Result<f64> {
    value.as_f64().context("missing retail measurement")
}

fn verify_selection(study: &Value) -> Result<()> {
    let search = &study["validation_search"];
    let fit = &study["training"];
    let trials = search["leaderboard"]
        .as_array()
        .context("missing retail feature study")?;
    ensure!(
        trials.len() == 3
            && search["metric"] == "1 - ndcg_at_10"
            && fit["inputs"] == search["inputs"]
            && fit["inputs"]["train"]["rows"] == 241_152
            && fit["inputs"]["validation"]["rows"] == 373_760,
        "retail study must compare the same training and validation inputs"
    );
    let mut previous = 0.;
    for (trial, omitted) in trials.iter().zip([
        json!(["days_since"]),
        json!([]),
        json!(["co_purchase", "days_since"]),
    ]) {
        let runs = trial["runs"].as_array().context("missing paired fits")?;
        ensure!(
            runs.len() == 3
                && trial["drop_features"] == omitted
                && trial["training"] == trials[0]["training"]
                && trial["model"] == trials[0]["model"],
            "retail feature study changed settings"
        );
        let mut scores = Vec::new();
        for (run, seed) in runs.iter().zip([42, 7, 123]) {
            let loss = number(&run["score"])?;
            ensure!(
                run["seed"] == seed && (0. ..=1.).contains(&loss),
                "invalid retail seed or score"
            );
            scores.push(loss);
        }
        let mean = scores.iter().sum::<f64>() / 3.;
        let variance = scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 3.;
        ensure!(
            mean >= previous
                && (mean - number(&trial["mean_score"])?).abs() < 1e-12
                && (variance.sqrt() - number(&trial["stddev"])?).abs() < 1e-12,
            "retail validation summary disagrees with individual fits"
        );
        previous = mean;
    }
    let selected = &trials[0]["runs"][0];
    ensure!(
        selected["content_sha256"] == study["content_sha256"]
            && selected["best_epoch"] == fit["best"]["epoch"]
            && fit["best"]["metrics"] == study["validation"]["ranknet"]
            && (1. - number(&selected["score"])? - number(&fit["best"]["metrics"]["ndcg_at_10"])?)
                .abs()
                < 1e-12,
        "retail refit disagrees with the first seed of the selected trial"
    );
    Ok(())
}

#[derive(Deserialize)]
struct Shortlist {
    k: u64,
    returned: u64,
    hits: u64,
    groups_with_hit: u64,
    hit_rate: f64,
    precision: f64,
    recall: f64,
    mrr: f64,
    ndcg: f64,
}

fn verify_shortlists(study: &Value, data: &Value) -> Result<()> {
    ensure!(
        data["model_content_sha256"] == study["content_sha256"],
        "shortlist model differs from the selected retail model"
    );
    for (split, eligible, positives) in [("validation", 1161, 9215), ("test", 1521, 11327)] {
        for method in ["ranknet", "repeats", "content", "popularity"] {
            let base = &study[split][method];
            let report = &data[split][method];
            ensure!(
                base.as_object()
                    .is_some_and(|fields| fields.iter().all(|(k, v)| report[k] == *v))
                    && report["positive_rows"] == positives,
                "{split} {method} differs from the original retail study"
            );
            let lists: [Shortlist; 4] = serde_json::from_value(report["at_k"].clone())?;
            let (mut shoppers, mut hits, mut recall, mut mrr) = (0, 0, 0., 0.);
            for (r, k) in lists.iter().zip([1, 3, 5, 10]) {
                // Every eligible shopper has exactly 128 candidates. Only in
                // this equal-length case does pooled precision equal the mean.
                ensure!(
                    r.k == k
                        && r.returned == k * eligible
                        && (shoppers..=eligible).contains(&r.groups_with_hit)
                        && (hits.max(r.groups_with_hit)..=positives.min(k * r.groups_with_hit))
                            .contains(&r.hits)
                        && (r.hit_rate - r.groups_with_hit as f64 / eligible as f64).abs() < 1e-12
                        && (r.precision - r.hits as f64 / r.returned as f64).abs() < 1e-12
                        && (recall..=r.hit_rate + 1e-12).contains(&r.recall)
                        && (mrr..=r.hit_rate + 1e-12).contains(&r.mrr)
                        && (0. ..=r.hit_rate + 1e-12).contains(&r.ndcg),
                    "inconsistent {split} {method} counts or scores at k={k}"
                );
                (shoppers, hits, recall, mrr) = (r.groups_with_hit, r.hits, r.recall, r.mrr);
            }
            ensure!(
                lists[3].ndcg == number(&base["ndcg_at_10"])?
                    && lists[3].mrr == number(&base["mrr_at_10"])?,
                "unexpected {split} {method} scores at ten"
            );
        }
    }
    Ok(())
}

fn verify_timings(data: &Value) -> Result<()> {
    let runs = data["matched_runs"]
        .as_array()
        .context("missing retail runs")?;
    ensure!(runs.len() == 6, "expected three pairs of retail runs");
    for round in 1..=3 {
        for name in ["original", "at_k"] {
            let run = runs
                .iter()
                .find(|r| r["round"] == round && r["name"] == name)
                .context("missing retail timing pair")?;
            let stats = &run["stats"];
            let seconds = number(&stats["elapsed_seconds"])?;
            let bytes = number(&stats["peak_rss_bytes"])?;
            ensure!(
                stats["process_scope"] == "retail"
                    && stats["split"] == "test.csv"
                    && seconds > 0.
                    && seconds <= number(&run["wall"])?
                    && bytes > 0.
                    && (bytes * 100. / 1_048_576.).round_ties_even() / 100.
                        == number(&stats["peak_rss_mib"])?,
                "invalid retail timing or peak RAM for {name} round {round}"
            );
        }
    }
    Ok(())
}

pub(super) fn figures(data: &Path) -> Result<Vec<(&'static str, String)>> {
    let study: Value =
        serde_json::from_reader(File::open(data.join("native-retail-604eb12.json"))?)?;
    for file in ["catalog.csv", "events.csv", "ranking.yaml", "ablation.yaml"] {
        let actual = crate::install::sha256(File::open(Path::new("examples/retail").join(file))?)?;
        ensure!(
            study["source_sha256"][file] == actual,
            "changed retail input: {file}"
        );
    }
    verify_selection(&study)?;
    let mut figures = Vec::new();
    for (name, metric, title, subtitle) in [
        (
            "retail-ndcg",
            "ndcg_at_10",
            "NDCG@10",
            "Reward purchases near the top",
        ),
        (
            "retail-mrr",
            "mrr_at_10",
            "MRR@10",
            "Reward an early first purchase match",
        ),
    ] {
        let mut groups = Vec::new();
        for (split, title, shoppers, skipped) in [
            (
                "validation",
                "Validation · 1,161 of 2,920 shoppers",
                2920,
                1759,
            ),
            ("test", "Test · 1,521 of 3,351 shoppers", 3351, 1830),
        ] {
            let mut bars = Vec::new();
            for (method, label) in [
                ("popularity", "Popularity"),
                ("repeats", "Repeats"),
                ("content", "Text cosine"),
                ("ranknet", "RankNet"),
            ] {
                let row = &study[split][method];
                let score = number(&row[metric])?;
                ensure!(
                    row["kind"] == "ranking"
                        && row["rows"] == 128 * shoppers
                        && row["groups"] == shoppers
                        && row["skipped_zero_gain"] == skipped
                        && (0. ..=1.).contains(&score),
                    "inconsistent retail {split} {method} on {metric}"
                );
                bars.push((label, score));
            }
            groups.push(Group { title, bars });
        }
        figures.push((name, panel(title, subtitle, true, 4, &groups)?));
    }
    let shortlists: Value =
        serde_json::from_reader(File::open(data.join("native-retail-shortlists.json"))?)?;
    verify_shortlists(&study, &shortlists)?;
    verify_timings(&shortlists)?;
    let test = &shortlists["test"];
    for (name, metric, title, subtitle) in [
        (
            "retail-hit-rate",
            "hit_rate",
            "Hit rate (%)",
            "Test · shoppers with at least one match",
        ),
        (
            "retail-recall",
            "recall",
            "Recall (%)",
            "Test · share of purchases found per shopper",
        ),
    ] {
        let mut groups = Vec::new();
        for (i, title) in ["1 slot", "3 slots", "5 slots", "10 slots"]
            .into_iter()
            .enumerate()
        {
            let mut bars = Vec::new();
            for (method, label) in [("repeats", "Repeats"), ("ranknet", "RankNet")] {
                bars.push((label, 100. * number(&test[method]["at_k"][i][metric])?));
            }
            groups.push(Group { title, bars });
        }
        figures.push((name, scaled_panel(title, subtitle, true, 2, &groups, 100.)?));
    }
    Ok(figures)
}
