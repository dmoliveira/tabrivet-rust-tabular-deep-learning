//! One verified pass supplies the console, tables, charts and both viewers.
mod queries;

use super::{Group, generated, grouped, panel, scaled_panel};
use crate::compare::paired::ranking::{self, Method, Summary};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn label(method: Method) -> &'static str {
    match method {
        Method::Uniform => "Uniform",
        Method::Swap => "Swap",
        Method::XGBoost => "XGBoost",
    }
}

fn mib(bytes: Option<u64>) -> Result<f64> {
    Ok(bytes.context("missing published peak")? as f64 / 1_048_576.)
}

fn changes(studies: &[Summary], write: bool) -> Result<()> {
    let mut pairs = String::from(
        "| Dataset | Seed | Best epoch¹ | Δ NDCG ↑ | Better | Same | Worse |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut decisions = String::from(
        "| Dataset | Validation pick | Mean Δ ↑ | 95% interval | Δ with ties reversed ↑ |\n| --- | --- | ---: | ---: | ---: |\n",
    );
    for s in studies {
        let ex = &s.experiment;
        let name = ex.dataset.title();
        let c = s.comparison.as_ref().context("missing test comparison")?;
        let before = ex.paired(Method::Uniform)?;
        let after = ex.paired(Method::Swap)?;
        for (i, p) in c.pairs.iter().enumerate() {
            ensure!(before[i].case.seed == p.seed && after[i].case.seed == p.seed);
            writeln!(
                pairs,
                "| {name} | {} | {} → {} | {:+.6} | {} | {} | {} |",
                p.seed,
                before[i].selected,
                after[i].selected,
                p.delta,
                grouped(p.wins as u64),
                grouped(p.ties as u64),
                grouped(p.losses as u64)
            )?;
        }
        let [lo, hi] = c.interval;
        writeln!(
            decisions,
            "| {name} | {:?} | {:+.6} | [{lo:+.6}, {hi:+.6}] | {:+.6} |",
            ex.selected, c.delta, c.reverse_delta
        )?;
    }
    generated("design/rank-weighting-pairs.md", &pairs, write)?;
    generated("design/rank-weighting-changes.md", &decisions, write)
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let studies = ranking::verified(data)?;
    changes(&studies, write)?;
    queries::generate(&studies, write)?;
    let mut scores = String::from(
        "| Dataset | Method | Validation NDCG ↑ | Test NDCG ↑ | Test MRR ↑ | Test hit rate ↑ | Test NDCG · reversed ↑ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Dataset | Method | Fit ms ↓ | Peak MiB ↓ | Validation ms ↓ | Peak MiB ↓ | Test ms ↓ | Peak MiB ↓ | Model bytes ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut calls = String::from(
        "| Dataset | Method | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Queries/s ↑ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut plots = std::array::from_fn::<_, 4, _>(|_| vec![]);
    let mut choices = json!({});
    let mut rows = vec![];
    for s in &studies {
        let ex = &s.experiment;
        let title = ex.dataset.title();
        choices[title] = json!(ex.selected);
        let mut groups = std::array::from_fn::<_, 4, _>(|_| Group {
            title,
            bars: vec![],
        });
        for arm in &s.arms {
            let method = label(arm.method);
            let fits = ex.paired(arm.method)?;
            let selected = if arm.method == ex.selected { "**" } else { "" };
            let test = arm.test.context("missing test scores")?;
            let reversed = arm.reversed.context("missing tie check")?;
            writeln!(
                scores,
                "| {title} | {selected}{method}{selected} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} |",
                arm.validation.ndcg, test.ndcg, test.mrr, test.hit_rate, reversed.ndcg
            )?;
            let train = &arm.fit;
            let validation = &arm.validation_cost;
            let export = arm.test_cost.as_ref().context("missing test timing")?;
            let mut bytes = fits.map(|f| f.model_bytes);
            bytes.sort_unstable();
            writeln!(
                costs,
                "| {title} | {method} | {:.2} | {:.3} | {:.2} | {:.3} | {:.2} | {:.3} | {} |",
                train.ms,
                mib(train.peak)?,
                validation.ms,
                mib(validation.peak)?,
                export.ms,
                mib(export.peak)?,
                grouped(bytes[1])
            )?;
            let t = arm.requests;
            writeln!(
                calls,
                "| {title} | {method} | {:.3} | {:.3} | {:.3} | {} | {:.3} |",
                t.p50,
                t.p95,
                t.p99,
                grouped(t.rate.round() as u64),
                mib(t.peak)?
            )?;
            let values = [arm.validation.ndcg, test.ndcg, t.p95, mib(t.peak)?];
            for (group, value) in groups.iter_mut().zip(values) {
                group.bars.push((method, value));
            }
            // Fit arrays are in seed order; serving arrays are in round order.
            rows.push(json!({
                "dataset": title, "method": method,
                "validation": fits.map(|f| f.exports["validation"].stable),
                "test": fits.map(|f| f.exports["test"].stable),
                "reversed": fits.map(|f| f.exports["test"].reversed),
                "fit": fits.map(|f| f.process.wall_seconds * 1000.),
                "fit_peak": fits.map(|f| f.process.peak_rss_bytes),
                "export": fits.map(|f| f.exports["test"].process.wall_seconds * 1000.),
                "export_peak": fits.map(|f| f.exports["test"].process.peak_rss_bytes),
                "model": fits.map(|f| f.model_bytes),
                "requests": arm.rounds,
            }));
        }
        for (plot, group) in plots.iter_mut().zip(groups) {
            plot.push(group);
        }
    }
    let view = json!({"choices":choices, "rows":rows});
    generated(
        "design/rank-weighting-view.json",
        &format!("{view}\n"),
        write,
    )?;
    generated("design/rank-weighting-scores.md", &scores, write)?;
    generated("design/rank-weighting-costs.md", &costs, write)?;
    generated("design/rank-weighting-calls.md", &calls, write)?;
    let [validation, test, speed, ram] = plots;
    let quality = "NDCG@10 · mean of three seeds · scale 0–1";
    let serving = "One encoded query · seed 42 · three processes";
    Ok(vec![
        (
            "rank-validation",
            scaled_panel("Validation", quality, true, 5, &validation, 1.)?,
        ),
        (
            "rank-test",
            scaled_panel("Test", quality, true, 5, &test, 1.)?,
        ),
        (
            "rank-p95",
            panel("Warm p95 (µs)", serving, false, 3, &speed)?,
        ),
        (
            "rank-ram",
            panel("Serving RAM (MiB)", serving, false, 3, &ram)?,
        ),
    ])
}
