//! Two ways to average the same sixth-click errors. Unit-weight controls
//! are checked during replay but never enter summaries or cost medians.
use super::{Group, generated, grouped, scaled_panel};
use crate::compare::{
    atlas::Timing,
    paired::sections::{self, Engine, Fit, Policy, Study, mean},
    report::median,
};
use anyhow::{Context, Result};
use serde_json::json;
use std::{fmt::Write, path::Path};

const LEARNERS: [Engine; 2] = [Engine::TabRivet, Engine::XGBoost];

fn values(fit: &Fit, split: &str) -> [f64; 3] {
    let score = &fit.exports[split].score;
    let v = &score.visitors;
    [
        score.section_loss,
        v.log_loss,
        100. * v.hits as f64 / v.rows as f64,
    ]
}

fn costs(times: [&Timing; 3]) -> Result<(f64, f64)> {
    let mut bytes = times
        .into_iter()
        .map(|t| t.peak_rss_bytes.map(|b| b as f64))
        .collect::<Option<Vec<_>>>()
        .context("missing section process peak")?;
    Ok((
        median(&mut times.map(|t| t.wall_seconds)),
        median(&mut bytes) / 1048576.,
    ))
}

fn groups(study: &Study, write: bool) -> Result<()> {
    let d = &study.design;
    let mut table = String::from(
        "| Current section | Train | Weight | Test | TabRivet Δ | XGBoost Δ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let counts = |split: &str| study.fits[0].exports[split].score.groups.map(|v| v.rows);
    for (i, n) in counts("test").into_iter().enumerate() {
        let name = d["sections"][i].as_str().context("missing name")?;
        let raw = grouped(d["counts"][i].as_u64().context("missing count")?);
        let weight = d["weights"][i].as_f64().context("missing section weight")?;
        write!(
            table,
            "| {name} | {raw} | {weight:.3} | {} |",
            grouped(n as u64)
        )?;
        for engine in LEARNERS {
            let loss = |p| -> Result<_> {
                Ok(mean(
                    study
                        .fits(engine, p)?
                        .map(|fit| fit.exports["test"].score.groups[i].log_loss),
                ))
            };
            write!(
                table,
                " {:+.5} |",
                loss(Policy::Section)? - loss(Policy::Visitor)?
            )?;
        }
        writeln!(table)?;
    }
    generated("design/sections-groups.md", &table, write)?;
    let mut scores = Vec::new();
    for fit in study.fits.iter().filter(|f| f.case.policy != Policy::Unit) {
        let mut item = serde_json::to_value(fit.case)?;
        for (split, export) in &fit.exports {
            let score = &export.score;
            item[split] = json!({
                "loss":score.groups.map(|g|g.log_loss),
                "hits":score.groups.map(|g|g.hits)
            });
        }
        scores.push(item);
    }
    let view = json!({
        "names":d["sections"],"train":d["counts"],"weights":d["weights"],
        "validation":counts("validation"),"test":counts("test"),"fits":scores,
    });
    generated("design/sections-view.json", &format!("{view}\n"), write)
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = sections::verified(data)?;
    groups(&study, write)?;
    let header = "| Model | Training | Section loss ↓ | Visitor loss ↓ | Top 3 ↑ |\n| --- | --- | ---: | ---: | ---: |\n";
    let mut summary = [header.to_owned(), header.to_owned()];
    let mut pairs = String::from(
        "| Model | Seed | Selected steps | Section Δ ↓ | Visitor Δ ↓ | Top 3 Δ (pp) ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = String::from(
        "| Model | Training | Fit s ↓ | Peak MiB ↓ | Test ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut plots = std::array::from_fn::<_, 2, _>(|_| {
        ["Train by visitor", "Train by section"].map(|title| Group {
            title,
            bars: Vec::new(),
        })
    });
    for engine in LEARNERS {
        let name = match engine {
            Engine::TabRivet => "TabRivet",
            Engine::XGBoost => "XGBoost",
        };
        let mut deltas = [[0.; 3]; 3];
        let paired = [
            study.fits(engine, Policy::Visitor)?,
            study.fits(engine, Policy::Section)?,
        ];
        for (i, (before, after)) in paired[0].into_iter().zip(paired[1]).enumerate() {
            let (x, y) = (values(before, "test"), values(after, "test"));
            let [s, v, h] = std::array::from_fn(|j| y[j] - x[j]);
            deltas[i] = [s, v, h];
            writeln!(
                pairs,
                "| {name} | {} | {} → {} | {s:+.6} | {v:+.6} | {h:+.3} |",
                before.case.seed, before.selected, after.selected
            )?;
        }
        let delta = |j| mean(deltas.map(|r| r[j]));
        writeln!(
            pairs,
            "| {name} | Mean | — | **{:+.6}** | **{:+.6}** | **{:+.3}** |",
            delta(0),
            delta(1),
            delta(2)
        )?;
        for (i, (runs, label)) in paired.into_iter().zip(["Visitor", "Section"]).enumerate() {
            let (seconds, ram) = costs(runs.map(|f| &f.process))?;
            let (export, peak) = costs(runs.map(|f| &f.exports["test"].process))?;
            writeln!(
                times,
                "| {name} | {label} | {seconds:.3} | {ram:.2} | {:.2} | {peak:.2} |",
                1e3 * export
            )?;
            for (table, split) in summary.iter_mut().zip(["validation", "test"]) {
                let avg = |j| mean(runs.map(|r| values(r, split)[j]));
                let (s, v, h) = (avg(0), avg(1), avg(2));
                writeln!(table, "| {name} | {label} | {s:.6} | {v:.6} | {h:.3}% |")?;
                if split == "test" {
                    plots[0][i].bars.push((name, s));
                    plots[1][i].bars.push((name, v));
                }
            }
        }
    }
    generated("design/sections-validation.md", &summary[0], write)?;
    generated("design/sections-scores.md", &summary[1], write)?;
    generated("design/sections-pairs.md", &pairs, write)?;
    generated("design/sections-costs.md", &times, write)?;
    let caption = "37,276 visitors · log loss in nats · 3 seeds";
    let max = plots
        .iter()
        .flatten()
        .flat_map(|g| g.bars.iter().map(|b| b.1))
        .fold(0., f64::max);
    Ok(vec![
        (
            "sections-macro",
            scaled_panel("By section", caption, false, 5, &plots[0], max)?,
        ),
        (
            "sections-visitors",
            scaled_panel("By visitor", caption, false, 5, &plots[1], max)?,
        ),
    ])
}
