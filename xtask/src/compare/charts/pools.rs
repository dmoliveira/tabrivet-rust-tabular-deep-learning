//! The lesson uses one ranker for all display rules. Match its raw order
//! with the untrained controls and its votes order with the graph lesson.
use super::{Group, generated, panel};
use crate::compare::{digest, pools::comparisons, read_json};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{fmt::Write, path::Path};

#[derive(Deserialize)]
struct Shelf {
    order: String,
    policy: String,
    step: usize,
    ndcg_at_10: f64,
    recall_at_10: f64,
    repeat_hits: u64,
    new_hits: u64,
    buyers_with_new_hit: u64,
    distinct_at_10: u64,
    returned: usize,
}

fn lesson(dir: &Path, write: bool) -> Result<()> {
    let path = dir.join("notebook-repeats.csv");
    // All ten intervals were checked against independent full-catalog scores.
    ensure!(
        digest(&path)? == "677bf7de5f3df9db20ccfbeea5b88a07eee5791322f3b26bfe67393be3d92d6a",
        "lesson 16 differs from the verified exports"
    );
    let rows = csv::Reader::from_path(path)?
        .deserialize()
        .collect::<csv::Result<Vec<Shelf>>>()?;
    let prior = read_json(&dir.join("native-repeats.json"))?;
    let compact = &prior["cases"][0]["report"];
    let base = &compact["windows"][2]["rows"];
    let mut table = String::from(
        "| Shelf | NDCG@10 ↑ | Recall@10 ↑ | First-time hits ↑ | Buyers with one ↑ | Repeat hits ↑ | Distinct |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    ensure!(rows.len() == 26, "incomplete lesson 16");
    for (i, (raw, net)) in rows[..13].iter().zip(&rows[13..]).enumerate() {
        let name = match i {
            0 => "Votes",
            1 => "Bonus",
            2 => "Unseen",
            _ => "Mixed",
        };
        let step = i.saturating_sub(2);
        for (order, r) in [("raw", raw), ("RankNet", net)] {
            ensure!(
                r.order == order
                    && r.policy == name
                    && r.step == step
                    && r.returned == 29_200
                    && r.buyers_with_new_hit <= r.new_hits
                    && (step != 1 && name != "Unseen" || r.repeat_hits == 0),
                "unexpected shelf or interval"
            );
        }
        if let Some(control) = match i {
            0 => Some(&base[0]["outcome"]),
            1 => Some(&base[4]["outcome"]),
            5 => Some(&compact["reserved"]),
            _ => None,
        } {
            let hits = &control["report"]["at_k"][0];
            let q = &control["report"]["recommendations"];
            let rank = &q["ranking"]["at_k"][0];
            ensure!(
                rank["recall"] == raw.recall_at_10
                    && rank["ndcg"] == raw.ndcg_at_10
                    && hits["new_hits"] == raw.new_hits
                    && hits["repeat_hits"] == raw.repeat_hits
                    && hits["groups_with_new_hit"] == raw.buyers_with_new_hit
                    && q["exposure"][0]["distinct_items"] == raw.distinct_at_10,
                "raw shelf differs from the repeat study"
            );
        }
        let label = if step == 0 {
            name.into()
        } else {
            format!("1 in {step}")
        };
        writeln!(
            table,
            "| {label} | {:.5} → {:.5} | {:.2}% → {:.2}% | {} → {} | {} → {} | {} → {} | {} → {} |",
            raw.ndcg_at_10,
            net.ndcg_at_10,
            100. * raw.recall_at_10,
            100. * net.recall_at_10,
            raw.new_hits,
            net.new_hits,
            raw.buyers_with_new_hit,
            net.buyers_with_new_hit,
            raw.repeat_hits,
            net.repeat_hits,
            raw.distinct_at_10,
            net.distinct_at_10
        )?;
    }
    let mut matched = 0;
    for record in csv::Reader::from_path(dir.join("notebook-links.csv"))?.deserialize() {
        let (method, k, order, score, distinct): (String, usize, String, f64, u64) = record?;
        if method == "Votes" && k == 20 {
            let row = &rows[if order == "raw" { 0 } else { 13 }];
            ensure!(
                order == row.order && score == row.ndcg_at_10 && distinct == row.distinct_at_10,
                "lesson 15 and 16 disagree on votes"
            );
            matched += 1;
        }
    }
    ensure!(matched == 2, "missing votes control");
    generated("design/repeat-shelves.md", &table, write)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    lesson(dir, write)?;
    let mut times = String::from(
        "| Pools | Network rows ↓ | Rank ms ↓ | Wall ms ↓ | Paired Δ ms ↓ | Faster | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut rank = vec![];
    let mut peak = vec![];
    for c in comparisons(dir, true)? {
        let title = c.title;
        let [a, b] = c.rows;
        let [x, y] = c.rank_ms;
        let [s, t] = c.wall_ms;
        let [Some(p), Some(q)] = c.peak else {
            anyhow::bail!("missing peak RAM")
        };
        writeln!(
            times,
            "| {title} | {a} → {b} | {x:.2} → {y:.2} | {s:.2} → {t:.2} | {:+.2} | {}/6 | {p:.2} → {q:.2} |",
            c.paired_ms, c.faster
        )?;
        let group = |first, second| Group {
            title,
            bars: vec![("Separate", first), ("Shared", second)],
        };
        rank.push(group(x, y));
        peak.push(group(p, q));
    }
    generated("design/pool-times.md", &times, write)?;
    let scope = "Three pools · median of six processes";
    Ok(vec![
        ("pool-rank", panel("Ranking (ms)", scope, false, 2, &rank)?),
        ("pool-ram", panel("Peak RAM (MiB)", scope, false, 2, &peak)?),
    ])
}
