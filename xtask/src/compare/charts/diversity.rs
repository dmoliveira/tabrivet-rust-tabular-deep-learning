//! Keep the lesson's two overlap measures, example shelf and archive
//! metrics together. The worker times one similarity index at a time.
use super::{Group, generated, panel};
use crate::compare::{digest, diversity::comparisons};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fmt::Write, path::Path};

#[derive(Serialize, Deserialize)]
struct Shelf {
    signal: String,
    penalty: usize,
    ndcg: f64,
    recall: f64,
    distinct: usize,
    repeat_hits: u64,
    first_time_hits: u64,
    buyers_with_new_hit: u64,
    text_overlap: f64,
    buyer_overlap: f64,
    first_shelf: String,
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let path = dir.join("notebook-diversity.csv");
    ensure!(
        digest(&path)? == "2ad4b7bebc7804d7600d6d4046e9e977a9f7e64e3a27cd68d9397ec9968a20fc",
        "lesson 18 differs from the audited shelves"
    );
    let shelves = csv::Reader::from_path(path)?
        .deserialize()
        .collect::<csv::Result<Vec<Shelf>>>()?;
    ensure!(shelves.len() == 12, "incomplete diversity grid");
    let mut scores = String::from(
        "| Signal | Penalty | Text overlap ↓ | Buyer overlap ↓ | NDCG ↑ | Recall ↑ | Repeat hits ↑ | First-time hits ↑ | Buyers with one ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = String::from(
        "| Signal | Mode | Build ms ↓ | Six reranks ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let (mut overlap, mut quality, mut rank, mut ram) = (vec![], vec![], vec![], vec![]);
    for (i, c) in comparisons(dir, true)?.into_iter().enumerate() {
        let title = ["Text", "Buyers"][i];
        let rows = &shelves[6 * i..6 * i + 6];
        for (s, r) in rows.iter().zip(c.rows) {
            let ids = s
                .first_shelf
                .split_ascii_whitespace()
                .map(str::parse::<u32>)
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(
                s.signal == title
                    && s.penalty == r.penalty
                    && s.ndcg == r.ndcg
                    && s.recall == r.recall
                    && s.distinct == r.distinct
                    && s.repeat_hits == r.repeat_hits
                    && s.first_time_hits == r.first_time_hits
                    && [s.text_overlap, s.buyer_overlap][i] == r.mean_positive_cosine
                    && ids.len() == 10
                    && ids[0] == 82
                    && ids
                        .iter()
                        .enumerate()
                        .all(|(j, id)| *id < 128 && !ids[..j].contains(id)),
                "disagreement between lesson and worker: {title} penalty {}",
                r.penalty
            );
            writeln!(
                scores,
                "| {title} | {} | {:.5} | {:.5} | {:.5} | {:.2}% | {} | {} | {} |",
                s.penalty,
                s.text_overlap,
                s.buyer_overlap,
                s.ndcg,
                100. * s.recall,
                s.repeat_hits,
                s.first_time_hits,
                s.buyers_with_new_hit
            )?;
        }
        let group = |value: fn(&Shelf) -> f64| Group {
            title,
            bars: ["RankNet", "P = 2", "P = 4", "P = 8", "P = 16", "P = 32"]
                .into_iter()
                .zip(rows.iter().map(value))
                .collect(),
        };
        overlap.push(group(|s| s.text_overlap));
        quality.push(group(|s| s.ndcg));
        let mut peak = Group {
            title,
            bars: vec![],
        };
        for (j, label) in ["Direct", "Cached", "4 threads"].into_iter().enumerate() {
            let mib = c.peak[j].context("missing diversity peak RAM")?;
            writeln!(
                times,
                "| {title} | {label} | {:.3} | {:.2} | {:.2} | {mib:.2} |",
                c.build_ms[j], c.rerank_ms[j], c.wall_ms[j]
            )?;
            peak.bars.push((label, mib));
        }
        ram.push(peak);
        rank.push(Group {
            title,
            bars: vec![("1 thread", c.rerank_ms[1]), ("4 threads", c.rerank_ms[2])],
        });
    }
    generated("design/diversity-scores.md", &scores, write)?;
    generated("design/diversity-times.md", &times, write)?;
    generated(
        "design/diversity.json",
        &(serde_json::to_string(&shelves)? + "\n"),
        write,
    )?;
    Ok(vec![
        (
            "diversity-overlap",
            panel(
                "Text overlap",
                "Same ruler · 131,400 pairs per setting",
                false,
                5,
                &overlap,
            )?,
        ),
        (
            "diversity-ndcg",
            panel(
                "NDCG@10",
                "Validation · 1,161 returning buyers",
                true,
                5,
                &quality,
            )?,
        ),
        (
            "diversity-rank",
            panel(
                "Six reranks (ms)",
                "With cache · 2,920 shoppers per pass",
                false,
                2,
                &rank,
            )?,
        ),
        (
            "diversity-ram",
            panel(
                "Peak RAM (MiB)",
                "Whole process · median of six runs",
                false,
                2,
                &ram,
            )?,
        ),
    ])
}
