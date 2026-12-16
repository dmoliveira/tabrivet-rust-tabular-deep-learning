//! Per-query scores are computed once per window. The timings repeat the
//! same deterministic operation and do not create extra quality samples.
use super::{Group, generated, grouped, list, number, paired_costs, panel, scaled_panel};
use crate::compare::story_search;
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

pub(super) const NAMES: [&str; 2] = ["June", "July–August"];
const METHODS: [(&str, &str); 2] = [("tfidf", "TF-IDF"), ("bm25", "BM25")];

pub(super) const CUTOFFS: &str = "| Archive | Method | k | Hit rate ↑ | Precision ↑ | Recall ↑ | MRR ↑ | MAP ↑ | MAP all ↑ | NDCG ↑ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";

pub(super) fn cutoffs(table: &mut String, title: &str, method: &str, points: &Value) -> Result<()> {
    for scores in list(points)? {
        write!(table, "| {title} | {method} | {} |", scores["k"])?;
        for metric in [
            "hit_rate",
            "precision",
            "recall",
            "mrr",
            "map",
            "map_all",
            "ndcg",
        ] {
            write!(table, " {:.6} |", number(&scores[metric])?)?;
        }
        table.push('\n');
    }
    Ok(())
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = story_search::replay(dir)?;
    let mut quality = String::from(CUTOFFS);
    let mut decisions = String::from(
        "| Archive | BM25 better | Tied | Worse | Δ NDCG@10 ↑ | Stories | Equal-story NDCG@10 ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut sizes = String::from(
        "| Archive | Catalog | Queries | Terms | Postings | Matches per method | TF-IDF bytes ↓ | BM25 bytes ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Archive | Measure | TF-IDF | BM25 | Paired Δ | BM25 lower |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer = vec![];
    let mut timings = vec![];
    let (mut ranking, mut hit, mut wall, mut peak) = (vec![], vec![], vec![], vec![]);
    let count =
        |v: &Value| -> Result<String> { Ok(grouped(v.as_u64().context("expected count")?)) };
    for (title, w) in NAMES.into_iter().zip(list(&report["windows"])?) {
        let q = &w["quality"];
        let wins = &w["bm25_win_tie_loss"];
        writeln!(
            decisions,
            "| {title} | {} | {} | {} | {:+.6} | {} | {:.6} → {:.6} |",
            count(&wins[0])?,
            count(&wins[1])?,
            count(&wins[2])?,
            number(&w["ndcg_at_10_delta"])?,
            count(&w["eligible_stories"])?,
            number(&q["tfidf"]["equal_story_ndcg_at_10"])?,
            number(&q["bm25"]["equal_story_ndcg_at_10"])?
        )?;
        writeln!(
            sizes,
            "| {title} | {} | {} | {} | {} | {} | {} | {} |",
            count(&w["catalog"])?,
            count(&w["queries"])?,
            count(&w["layout"]["terms"])?,
            count(&w["layout"]["postings"])?,
            count(&q["tfidf"]["matches"])?,
            count(&q["tfidf"]["index_bytes"])?,
            count(&q["bm25"]["index_bytes"])?
        )?;
        for (key, method) in METHODS {
            cutoffs(&mut quality, title, method, &q[key]["at_k"])?;
        }
        let cost = &w["costs"];
        paired_costs(&mut costs, cost, &format!("{title} | "), "Operation ms ↓")?;
        let group = |a: &Value, b: &Value| -> Result<Group> {
            Ok(Group {
                title,
                bars: vec![("TF-IDF", number(a)?), ("BM25", number(b)?)],
            })
        };
        for (values, measure) in [(&mut ranking, "ndcg"), (&mut hit, "hit_rate")] {
            values.push(group(
                &q["tfidf"]["at_k"][3][measure],
                &q["bm25"]["at_k"][3][measure],
            )?);
        }
        for (values, measure) in [(&mut wall, "wall_ms"), (&mut peak, "peak_mib")] {
            values.push(group(
                &cost[measure]["previous"],
                &cost[measure]["current"],
            )?);
        }
        viewer.push(
            json!({"name":title,"examples":w["examples"],"eligible":w["eligible"],
            "scores":[q["tfidf"]["at_k"],q["bm25"]["at_k"]]}),
        );
        timings.push(json!({"name":title,"queries":w["queries"],"catalog":w["catalog"],
            "wall_ms":cost["wall_ms"],"operation_ms":cost["operation_ms"],"peak_mib":cost["peak_mib"]}));
    }
    generated("design/story-search-quality.md", &quality, write)?;
    generated("design/story-search-decisions.md", &decisions, write)?;
    generated("design/story-search-sizes.md", &sizes, write)?;
    generated("design/story-search-costs.md", &costs, write)?;
    generated(
        "design/story-search.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    generated(
        "design/story-search-costs.json",
        &format!("{}\n", json!(timings)),
        write,
    )?;
    let scope = "Same story · eligible queries · scale 0–1";
    let clock = "Build, search and export · six processes";
    Ok(vec![
        (
            "story-ndcg",
            scaled_panel("NDCG@10", scope, true, 4, &ranking, 1.)?,
        ),
        (
            "story-hits",
            scaled_panel("Hit rate@10", scope, true, 4, &hit, 1.)?,
        ),
        (
            "story-time",
            panel("Wall time (ms)", clock, false, 1, &wall)?,
        ),
        (
            "story-ram",
            panel("Peak RAM (MiB)", clock, false, 3, &peak)?,
        ),
    ])
}
