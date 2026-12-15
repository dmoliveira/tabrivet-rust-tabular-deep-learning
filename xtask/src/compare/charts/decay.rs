//! Paired October–November forecasts. Display actual shoppers, never
//! treating multiple purchases by one buyer as independent draws.
use super::{Group, candidates::count, generated, grouped, number, panel};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const RULES: [(&str, &str); 7] = [
    ("count", "Count"),
    ("decay", "Decay"),
    ("scale", "Scale"),
    ("votes", "Votes"),
    ("count_one", "Count +1"),
    ("history", "History"),
    ("reserved", "1 in 3"),
];

fn quality(w: &Value, width: u64, scores: &mut String, exposure: &mut String) -> Result<()> {
    for (rule, label) in RULES {
        let report = &w["methods"][rule]["report"];
        let q = &report["recommendations"];
        let at = &q["ranking"]["at_k"];
        let d = &report["at_k"];
        let a = &q["exposure"][0];
        let b = &q["exposure"][1];
        writeln!(
            scores,
            "| {width} | {label} | {:.5} | {:.2}% | {} / {} | {} | {} / {} | {} |",
            number(&at[0]["ndcg"])?,
            number(&at[1]["recall"])? * 100.,
            d[0]["repeat_hits"],
            d[0]["new_hits"],
            d[0]["groups_with_new_hit"],
            d[1]["repeat_hits"],
            d[1]["new_hits"],
            d[1]["groups_with_new_hit"]
        )?;
        writeln!(
            exposure,
            "| {width} | {label} | {} | {} | {} | {} | {} | {} |",
            a["returned"],
            a["lists_shorter_than_k"],
            a["distinct_items"],
            b["returned"],
            b["lists_shorter_than_k"],
            b["distinct_items"]
        )?;
    }
    Ok(())
}

fn effects(case: &Value, pairs: &mut String, changes: &mut String) -> Result<Value> {
    let width = &case["products"];
    let mut viewer = json!({"products":width});
    let c = &case["pairs"]["decay_minus_count"];
    ensure!(case["different_lengths"] == 0 && c["shorter"] == c["all"]);
    for (key, name) in [
        ("all", "All"),
        ("recent", "≤30 days"),
        ("older", ">30 days"),
    ] {
        let p = &c[key];
        viewer[key] = p.clone();
        for (metric, label) in [("ndcg10", "NDCG@10"), ("recall50", "Recall@50")] {
            let s = &p[metric];
            writeln!(
                pairs,
                "| {width} | {name} | {label} | {:.5} | {:.5} | {:+.5} | [{:+.5}, {:+.5}] | {} / {} / {} |",
                number(&s["means"][1])?,
                number(&s["means"][0])?,
                number(&s["mean_delta"])?,
                number(&s["ci95"][0])?,
                number(&s["ci95"][1])?,
                s["wins"],
                s["ties"],
                s["losses"]
            )?;
        }
    }
    for (key, label) in [
        ("decay_minus_count", "Decay − count"),
        ("decay_minus_scale", "Decay − scale"),
        ("decay_minus_votes", "Decay − votes"),
        ("count_minus_votes", "Count − votes"),
        ("scale_minus_votes", "Scale − votes"),
    ] {
        let p = &case["pairs"][key]["all"];
        writeln!(
            changes,
            "| {width} | {label} | {} / {} | {} / {} | {} / {} | {} / {} |",
            p["gained_first_new"][0],
            p["lost_all_new"][0],
            p["gained_first_new"][1],
            p["lost_all_new"][1],
            p["new_hits_delta"][0],
            p["new_hits_delta"][1],
            p["repeat_hits_delta"][0],
            p["repeat_hits_delta"][1]
        )?;
    }
    Ok(viewer)
}

fn costs(case: &Value, table: &mut String) -> Result<()> {
    for (key, label) in [
        ("prefix_ms", "Prefix ms"),
        ("graph_ms", "Graph ms"),
        ("retrieval_ms", "Batch ms"),
        ("wall_ms", "Wall ms"),
        ("peak_mib", "Peak MiB"),
        ("p50_us", "p50 µs"),
        ("p95_us", "p95 µs"),
        ("p99_us", "p99 µs"),
    ] {
        let r = &case["costs"][key];
        let range = |x: &Value| -> Result<String> {
            Ok(format!(
                "{:.3} [{:.3}, {:.3}]",
                number(&x["median"])?,
                number(&x["min"])?,
                number(&x["max"])?
            ))
        };
        writeln!(
            table,
            "| {} | {label} | {} | {} | {} | {:+.2}% | {}/12 |",
            case["products"],
            range(&r["count"])?,
            range(&r["decay"])?,
            range(&r["paired"])?,
            number(&r["paired_pct"]["median"])?,
            r["lower"]
        )?;
    }
    Ok(())
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (reports, summary) = crate::compare::decay::reports(dir)?;
    let mut scores = String::from(
        "| Products | Rule | NDCG@10 ↑ | Recall@50 ↑ | Repeat / new hits@10 | Buyers with new@10 | Repeat / new hits@50 | Buyers with new@50 |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut shown = String::from(
        "| Products | Rule | Slots filled@10 | Short@10 | Distinct@10 | Slots filled@50 | Short@50 | Distinct@50 |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut pairs = String::from(
        "| Products | Last purchase | Metric ↑ | Count | Decay | Paired Δ | 95% interval | Wins / ties / losses |\n| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut changes = String::from(
        "| Products | Comparison | Gained / lost@10 | Gained / lost@50 | Δ new hits@10 / 50 | Δ repeat hits@10 / 50 |\n| ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = String::from(
        "| Products | Cost ↓ | Count [min, max] | Decay [min, max] | Paired Δ [min, max] | Paired Δ % | Lower |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut data = vec![];
    let mut ranking = vec![];
    let mut discovery = vec![];
    let mut memory = vec![];
    let mut latency = vec![];
    for i in [1, 0] {
        let case = &summary["cases"][i];
        let width = count(&case["products"])?;
        let title = ["128 products", "2,877 products"][i];
        ensure!(title == format!("{} products", grouped(width)));
        let w = &reports[i];
        quality(w, width, &mut scores, &mut shown)?;
        data.push(effects(case, &mut pairs, &mut changes)?);
        costs(case, &mut times)?;
        let mut rank = Group {
            title,
            bars: vec![],
        };
        let mut buyers = Group {
            title,
            bars: vec![],
        };
        for (name, label) in RULES.into_iter().take(4) {
            let r = &w["methods"][name]["report"];
            rank.bars.push((
                label,
                number(&r["recommendations"]["ranking"]["ndcg_at_10"])?,
            ));
            buyers
                .bars
                .push((label, number(&r["at_k"][0]["groups_with_new_hit"])?));
        }
        ranking.push(rank);
        discovery.push(buyers);
        let cost = |key: &str| -> Result<Group> {
            let r = &case["costs"][key];
            Ok(Group {
                title,
                bars: vec![
                    ("Count", number(&r["count"]["median"])?),
                    ("Decay", number(&r["decay"]["median"])?),
                ],
            })
        };
        memory.push(cost("peak_mib")?);
        latency.push(cost("p95_us")?);
    }
    generated("design/decay-scores.md", &scores, write)?;
    generated("design/decay-exposure.md", &shown, write)?;
    generated("design/decay-pairs.md", &pairs, write)?;
    generated("design/decay-changes.md", &changes, write)?;
    generated("design/decay-times.md", &times, write)?;
    generated("design/decay.json", &format!("{}\n", json!(data)), write)?;
    let period = "October–November · returning buyers";
    Ok(vec![
        ("decay-ndcg", panel("NDCG@10", period, true, 5, &ranking)?),
        (
            "decay-new",
            panel(
                "New hit@10",
                "Buyers with a first-time hit · Oct–Nov",
                true,
                0,
                &discovery,
            )?,
        ),
        (
            "decay-peak",
            panel(
                "Peak RAM (MiB)",
                "Batch · median of 12 processes",
                false,
                3,
                &memory,
            )?,
        ),
        (
            "decay-p95",
            panel(
                "Warm p95 (µs)",
                "One shopper · median of 12 processes",
                false,
                3,
                &latency,
            )?,
        ),
    ])
}
