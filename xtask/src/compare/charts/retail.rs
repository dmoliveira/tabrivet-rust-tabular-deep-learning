//! Validate the retail study's paired fits and denominators before drawing it.
use super::{Group, panel};
use anyhow::{Context, Result, ensure};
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
    Ok(figures)
}
