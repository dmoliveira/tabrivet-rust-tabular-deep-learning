//! Show how the same predictions answer different ranking questions.
use super::{Group, generated, grouped, panel, rank_weighting::label, scaled_panel};
use crate::compare::paired::ranking::map;
use anyhow::{Context, Result};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = map::verified(data)?;
    let mut plots = std::array::from_fn::<_, 4, _>(|_| vec![]);
    let mut cutoffs = String::from(
        "| Dataset | Split | Method | MAP@1 ↑ | @3 ↑ | @5 ↑ | @10 ↑ |\n| --- | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut quality = String::from(
        "| Dataset | Method | MRR ↑ | MAP ↑ | NDCG ↑ | MAP · later first ↑ | Δ MAP |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Dataset | Split | Scores | Rows | Scoring ms ↓ | Wall ms ↓ | Peak bytes ↓ | MiB ↓ |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer = Vec::new();
    for group in study.summaries.as_chunks::<3>().0 {
        let title = group[0].dataset.title();
        let mut panels = std::array::from_fn::<_, 4, _>(|_| Group {
            title,
            bars: vec![],
        });
        for s in group {
            let method = label(s.method);
            let split = s.split;
            let [one, three, five, ten] = &s.stable;
            let reverse = s.reversed[3].map;
            let peak = s.peak_rss_bytes.context("missing published exit peak")?;
            let mib = s.peak_rss_mib.context("missing published exit MiB")?;
            let runs = s.indices.map(|i| &study.runs[i]);
            let q = runs[0].stable();
            writeln!(
                cutoffs,
                "| {title} | {split} | {method} | {:.6} | {:.6} | {:.6} | {:.6} |",
                one.map, three.map, five.map, ten.map
            )?;
            writeln!(
                costs,
                "| {title} | {split} | {method} | {} | {:.3} | {:.3} | {} | {mib:.3} |",
                grouped(q.rows as u64),
                s.operation_ms,
                s.wall_ms,
                grouped(peak)
            )?;
            viewer.push(json!({
                "dataset": title, "split": split, "method": method, "selected": s.selected,
                "groups": q.groups, "eligible": q.groups - q.skipped_zero_gain,
                "stable": s.stable, "reversed": s.reversed,
                "seeds": runs.map(|r| json!({
                    "stable": r.stable().at_k, "reversed": r.reversed().at_k,
                })),
            }));
            if split == "test" {
                writeln!(
                    quality,
                    "| {title} | {method} | {:.6} | {:.6} | {:.6} | {reverse:.6} | {:+.6} |",
                    ten.mrr,
                    ten.map,
                    ten.ndcg,
                    reverse - ten.map
                )?;
                for (plot, value) in panels
                    .iter_mut()
                    .zip([ten.map, reverse, s.operation_ms, mib])
                {
                    plot.bars.push((method, value));
                }
            }
        }
        if group[0].split == "test" {
            for (plot, group) in plots.iter_mut().zip(panels) {
                plot.push(group);
            }
        }
    }
    generated("design/rank-map-cutoffs.md", &cutoffs, write)?;
    generated("design/rank-map-quality.md", &quality, write)?;
    generated("design/rank-map-costs.md", &costs, write)?;
    let view = json!({"seeds": crate::compare::paired::SEEDS, "rows": viewer});
    generated("design/rank-map-view.json", &format!("{view}\n"), write)?;
    let [stable, reversed, time, ram] = plots;
    let scale = "Test · three-seed mean · scale 0–1";
    let cost = "Test CSVs · median of three processes";
    Ok(vec![
        (
            "rank-map",
            scaled_panel("MAP@10 · earlier first", scale, true, 5, &stable, 1.)?,
        ),
        (
            "rank-map-reversed",
            scaled_panel("MAP@10 · later first", scale, true, 5, &reversed, 1.)?,
        ),
        (
            "rank-map-time",
            panel("Score files (ms)", cost, false, 3, &time)?,
        ),
        (
            "rank-map-ram",
            panel("Peak RAM (MiB)", cost, false, 3, &ram)?,
        ),
    ])
}
