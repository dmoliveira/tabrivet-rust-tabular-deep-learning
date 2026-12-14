//! Keep the weighting study's quality, shopper changes and time/space
//! comparisons on the same catalogs, with explicit evaluation denominators.
use super::{
    Group,
    candidates::{count, matrix},
    generated,
    hybrid::Window,
    panel, scaled_panel,
};
use crate::compare::{
    read_json,
    repeats::{LABELS, comparisons},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let studies = comparisons(dir, true)?;
    let controls = read_json(&dir.join("native-hybrid.json"))?;
    let mut scores = String::from(
        "| Products | Rule | Early recall@50 ↑ | Recall@50 ↑ | NDCG@10 ↑ | Distinct@10 | Repeat / new hits@10 | Repeat / new hits@50 |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut shoppers = String::from(
        "| Products | Rule | Higher recall | Lower | Same | New hit@50 | Lost all new@50 ↓ |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = String::from(
        "| Products | Retrieval ms ↓ | Wall ms ↓ | Paired Δ ms ↓ | Faster | Peak MiB ↓ |\n| ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut explorer = vec![];
    let mut quality = vec![];
    let mut discovery = vec![];
    let mut wall = vec![];
    let mut peak = vec![];
    for (i, study) in studies.iter().enumerate() {
        let items = [128, 2877][i];
        let title = ["128 products", "2,877 products"][i];
        let mut recall = Group {
            title,
            bars: vec![],
        };
        let mut first = Group {
            title,
            bars: vec![],
        };
        let mut rules = vec![];
        for j in 0..3 {
            let prior = &controls["studies"][i]["results"][j]["report"];
            let users = count(&prior["history"]["rows"])?;
            let labels = count(&prior["labels"]["nonzero"])?;
            let skipped =
                count(&prior["outcomes"]["text"]["quality"]["ranking"]["skipped_zero_gain"])?;
            let cohort = Window {
                items,
                shoppers: users,
                buyers: users.checked_sub(skipped).context("invalid cohort")?,
                purchases: labels,
            };
            let w = &study.report["windows"][j];
            matrix(&w["graph"], items, items)?;
            let rows = w["rows"].as_array().context("missing rows")?;
            // Plain votes keep at most 50 of the full product's nonzeros
            // per row. The cached product must hold at least that many.
            let full = study.cached_bytes[j];
            let n = count(&rows[0]["outcome"]["report"]["recommendations"]["ranking"]["rows"])?;
            ensure!(
                full % 8 == 0
                    && (8 * (users + 1 + n)..=8 * (users + 1 + users * items)).contains(&full),
                "unexpected cached product size"
            );
            for o in rows
                .iter()
                .map(|r| &r["outcome"])
                .chain((j == 2).then_some(&study.report["reserved"]))
            {
                cohort.check(&o["report"]["recommendations"], &[10, 50])?;
            }
        }
        for (j, (label, outcome)) in LABELS.into_iter().zip(study.outcomes()).enumerate() {
            let r = &outcome["report"];
            let counts = &r["at_k"];
            let q = &r["recommendations"];
            let hit = |i: usize, k: &str| count(&counts[i][k]);
            let [r10, n10, r50, n50] = [
                hit(0, "repeat_hits")?,
                hit(0, "new_hits")?,
                hit(1, "repeat_hits")?,
                hit(1, "new_hits")?,
            ];
            let found = q["ranking"]["at_k"][1]["recall"]
                .as_f64()
                .context("recall")?;
            let ndcg = q["ranking"]["ndcg_at_10"].as_f64().context("NDCG")?;
            let shown = count(&q["exposure"][0]["distinct_items"])?;
            let early = study.report["early_recall"][j]
                .as_f64()
                .map_or_else(|| "—".into(), |v| format!("{:.3}%", 100. * v));
            let changes = &outcome["vs_votes_at_50"];
            let buyers = hit(1, "groups_with_new_hit")?;
            let lost = count(&changes["lost_all_new"])?;
            writeln!(
                scores,
                "| {items} | {label} | {early} | {:.2}% | {ndcg:.5} | {shown} | {r10} / {n10} | {r50} / {n50} |",
                100. * found
            )?;
            writeln!(
                shoppers,
                "| {items} | {label} | {} | {} | {} | {buyers} | {lost} |",
                changes["up"], changes["down"], changes["same"]
            )?;
            rules.push(json!({
                "recall":found, "ndcg":ndcg, "distinct":shown, "repeats":[r10,r50], "new":[n10,n50],
                "buyers":buyers, "changes":changes,
            }));
            recall.bars.push((label, 100. * found));
            first.bars.push((label, n10 as f64));
        }
        quality.push(recall);
        discovery.push(first);
        let [a, b] = study.retrieval_ms;
        let [c, d] = study.wall_ms;
        let [Some(e), Some(f)] = study.peak_mib else {
            anyhow::bail!("missing repeat peak RAM")
        };
        writeln!(
            times,
            "| {items} | {a:.2} → {b:.2} | {c:.2} → {d:.2} | {:+.2} | {}/6 | {e:.2} → {f:.2} |",
            study.paired_ms, study.faster
        )?;
        let pair = |x, y| Group {
            title,
            bars: vec![("Fused", x), ("Cached", y)],
        };
        wall.push(pair(c, d));
        peak.push(pair(e, f));
        explorer.push(json!({"products":items, "rules":rules}));
    }
    generated("design/repeat-scores.md", &scores, write)?;
    generated("design/repeat-buyers.md", &shoppers, write)?;
    generated("design/repeat-times.md", &times, write)?;
    generated(
        "design/repeats.json",
        &format!("{}\n", json!(explorer)),
        write,
    )?;
    let validation = "August–September · returning buyers";
    let scope = "Three windows · median of six processes";
    Ok(vec![
        (
            "repeat-recall",
            scaled_panel("Recall@50 (%)", validation, true, 2, &quality, 100.)?,
        ),
        (
            "repeat-new",
            panel("First-time hits@10", validation, true, 0, &discovery)?,
        ),
        (
            "repeat-wall",
            panel("Wall time (ms)", scope, false, 2, &wall)?,
        ),
        (
            "repeat-peak",
            panel("Peak RAM (MiB)", scope, false, 2, &peak)?,
        ),
    ])
}
