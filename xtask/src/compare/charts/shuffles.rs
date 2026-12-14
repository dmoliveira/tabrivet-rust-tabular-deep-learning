//! Show scores in their original units, rather than treating sensitivity
//! itself as a metric to maximize. Keep all ten draws for the explorer.
use super::{Group, generated, scaled_panel};
use crate::compare::shuffles;
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = shuffles::published(data)?;
    let examples = &study.examples;
    generated("design/shuffle-times.md", &study.workloads, write)?;
    generated("design/shuffle-rank-times.md", &study.ranking, write)?;
    generated("design/shuffle-queries.md", &study.queries.table, write)?;
    generated(
        "design/shuffle-queries.json",
        &format!("{}\n", study.queries.explorer),
        write,
    )?;
    generated(
        "design/shuffle-examples.json",
        &format!("{}\n", serde_json::to_string(examples)?),
        write,
    )?;
    let mut plots = Vec::new();
    for (case, (name, title, population, labels)) in examples.iter().zip([
        (
            "shuffle-mpg",
            "RMSE (mpg)",
            "Auto MPG · 58 cars",
            &[
                ("Weight", "weight"),
                ("Power", "horsepower"),
                ("Both", "weight,horsepower"),
            ][..],
        ),
        (
            "shuffle-cars",
            "NDCG@10",
            "Car Evaluation · 8 searches",
            &[
                ("Seats", "seats"),
                ("Safety", "safety"),
                ("Both", "seats,safety"),
                ("Query trio", "price,doors,boot"),
            ][..],
        ),
        (
            "shuffle-retail",
            "NDCG@10",
            "Online Retail · 1,161 shoppers with purchases",
            &[
                ("Text", "similarity"),
                ("Co-buy", "co_purchase"),
                ("Both", "similarity,co_purchase"),
            ][..],
        ),
        (
            "shuffle-msweb",
            "NDCG@10",
            "Microsoft Web · 3,398 visitors",
            &[
                ("Text", "text"),
                ("Co-visits", "cosine"),
                ("Both", "text,cosine"),
            ][..],
        ),
    ]) {
        let ranking = case.baseline["kind"] == "ranking";
        let score = case.baseline[if ranking { "ndcg_at_10" } else { "rmse" }]
            .as_f64()
            .context("missing original score")?;
        let mut bars = vec![("Original", score)];
        for &(label, columns) in labels {
            let effect = case
                .groups
                .iter()
                .find(|g| g.features.join(",") == columns)
                .context("missing shuffle effect")?;
            if columns == "text" {
                // The report records a loss increase; readers see score gains.
                let gains = effect.per_shuffle.map(|drop| -drop);
                let (svg, _) = lab::changes("Text · validation NDCG@10", &gains)?;
                plots.push(("shuffle-web-rounds", svg));
            }
            let value = if ranking {
                score - effect.loss_increase
            } else {
                score + effect.loss_increase
            };
            ensure!(!ranking || value <= 1., "invalid NDCG");
            bars.push((label, value));
        }
        plots.push((
            name,
            scaled_panel(
                title,
                population,
                ranking,
                if name == "shuffle-msweb" {
                    5
                } else if ranking {
                    4
                } else {
                    2
                },
                &[Group {
                    title: "Validation · mean over ten shuffles",
                    bars,
                }],
                if ranking { 1. } else { 0. },
            )?,
        ));
    }
    for ((name, title), results) in [
        ("shuffle-rank-all", "All inputs"),
        ("shuffle-rank-focused", "Chosen groups"),
    ]
    .into_iter()
    .zip(study.time_percent)
    {
        let groups = ["Car Evaluation", "Online Retail", "Microsoft Web"]
            .into_iter()
            .zip(results)
            .map(|(title, [a, b])| Group {
                title,
                bars: vec![("Full", 100.), ("Reuse · 1", a), ("Reuse · 2", b)],
            })
            .collect::<Vec<_>>();
        plots.push((
            name,
            scaled_panel(
                title,
                "Wall time · % of full scoring in each session",
                false,
                1,
                &groups,
                100.,
            )?,
        ));
    }
    // A slowdown in either panel can take the ratio above 100%. Use one
    // axis so that the control bar stays the same length across threads.
    let scale = study
        .queries
        .time_percent
        .iter()
        .flatten()
        .flatten()
        .copied()
        .fold(100., f64::max);
    for ((name, title), results) in [
        ("shuffle-queries-one", "One thread"),
        ("shuffle-queries-four", "Four threads"),
    ]
    .into_iter()
    .zip(study.queries.time_percent)
    {
        let groups = [
            "Car Evaluation",
            "Online Retail",
            "Microsoft Web",
            "Synthetic · 1,000 levels",
            "Microsoft Web · repeat",
        ]
        .into_iter()
        .zip(results)
        .map(|(title, [all, focus, context])| Group {
            title,
            bars: vec![
                ("Row reuse", 100.),
                ("Singles", all),
                ("Groups", focus),
                ("Context", context),
            ],
        })
        .collect::<Vec<_>>();
        plots.push((
            name,
            scaled_panel(
                title,
                "Wall time · % of row reuse for each request",
                false,
                1,
                &groups,
                scale,
            )?,
        ));
    }
    Ok(plots)
}
