//! Show scores in their original units, rather than treating sensitivity
//! itself as a metric to maximize. Keep all ten draws for the explorer.
use super::{Group, generated, scaled_panel};
use crate::compare::shuffles;
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (examples, table) = shuffles::published(data)?;
    generated("design/shuffle-times.md", &table, write)?;
    generated(
        "design/shuffle-examples.json",
        &format!("{}\n", serde_json::to_string(&examples)?),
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
                if ranking { 4 } else { 2 },
                &[Group {
                    title: "Validation · mean over ten shuffles",
                    bars,
                }],
                if ranking { 1. } else { 0. },
            )?,
        ));
    }
    Ok(plots)
}
