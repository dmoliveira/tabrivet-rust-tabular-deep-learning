//! All-query ID agreement, eligible-query ranking and 256-query batch
//! costs have different denominators. Keep them explicit in each view.
use super::{
    Group, generated, grouped, labeled_panel, list, number, panel, scaled_panel, story_search,
};
use crate::compare::story_search::engines;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const METHODS: [(&str, &str); 3] = [
    ("tabrivet", "TabRivet"),
    ("tantivy", "Tantivy"),
    ("bm25", "bm25"),
];
const MEASURES: [(&str, &str, usize); 6] = [
    ("build_ms", "Load and build ms", 3),
    ("query_export_ms", "Search and export ms", 3),
    ("operation_ms", "Operation ms", 3),
    ("wall_ms", "Wall ms", 3),
    ("peak_bytes", "Exit peak bytes", 0),
    ("peak_mib", "Exit peak MiB", 3),
];

fn count(v: &Value) -> Result<String> {
    Ok(grouped(v.as_u64().context("missing engine count")?))
}

fn median(costs: &Value, method: &str, key: &str) -> Result<f64> {
    if method == "tabrivet" {
        let v = &costs["tantivy"][key]["current"];
        ensure!(
            *v == costs["bm25"][key]["current"],
            "different TabRivet medians"
        );
        number(v)
    } else {
        number(&costs[method][key]["previous"])
    }
}

fn examples(w: &Value) -> Result<Vec<Value>> {
    let mut out = vec![];
    for (method, label) in METHODS[1..].iter().rev() {
        for (i, tag) in [(0, "better"), (2, "worse")] {
            let mut q = w["examples"][method][i].clone();
            if !q.is_null() {
                q["label"] = format!("{label} {tag}").into();
                out.push(q);
            }
        }
    }
    // The first tied query is the same for both comparisons in both archives.
    let mut tied = w["examples"]["tantivy"][1].clone();
    ensure!(tied.is_object() && tied == w["examples"]["bm25"][1]);
    tied["label"] = "All tied".into();
    out.push(tied);
    Ok(out)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = engines::replay(dir)?;
    let mut scope = String::from(
        "| Archive | Catalog | Words | Distinct words | Queries | Scored | Skipped | Scored stories |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut scores = String::from(
        "| Archive | Engine | NDCG@10 ↑ | Equal-story NDCG@10 ↑ | Hit rate@10 ↑ | Matches | Full lists | Empty |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut cutoffs = String::from(story_search::CUTOFFS);
    let mut outcomes = String::from(
        "| Archive | Engine | Better | Tied | Worse | Δ NDCG@10 ↑ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut agreement = String::from(
        "| Archive | Engine | Same first ID | Both empty | Same set | Same order | Same ID at rank | Same ID and bits | Ranks |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Archive | Engine | Build ms ↓ | Search + CSV ms ↓ | Operation ms ↓ | Wall ms ↓ | Peak bytes ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut paired = String::from(
        "| Archive | Other engine | Measure ↓ | Other | TabRivet | Paired Δ | TabRivet lower |\n| --- | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut rankings = vec![];
    let mut clocks = vec![];
    let (mut ndcg, mut changed, mut builds, mut searches, mut operations, mut peaks) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for (title, w) in story_search::NAMES.into_iter().zip(list(&study["cases"])?) {
        let q = &w["quality"];
        let stats = &q["tabrivet"]["diagnostics"];
        let c = &w["costs"];
        writeln!(
            scope,
            "| {title} | {} | {} | {} | {} | {} | {} | {} |",
            count(&w["catalog"])?,
            count(&stats["tokens"])?,
            count(&stats["terms"])?,
            count(&w["queries"])?,
            count(&w["eligible"])?,
            count(&w["skipped"])?,
            count(&w["eligible_stories"])?
        )?;
        let (mut means, mut differences) = (vec![], vec![]);
        for (key, method) in METHODS {
            let r = &q[key];
            let top = &r["at_k"][3];
            let mean = number(&top["ndcg"])?;
            means.push((method, mean));
            writeln!(
                scores,
                "| {title} | {method} | {mean:.9} | {:.9} | {:.6} | {} | {} | {} |",
                number(&r["equal_story_ndcg_at_10"])?,
                number(&top["hit_rate"])?,
                count(&r["matches"])?,
                count(&r["full_lists"])?,
                count(&r["empty_lists"])?
            )?;
            story_search::cutoffs(&mut cutoffs, title, method, &r["at_k"])?;
            write!(costs, "| {title} | {method} |")?;
            for (metric, label, digits) in MEASURES {
                let value = median(c, key, metric)?;
                if metric == "peak_bytes" {
                    write!(costs, " {} |", grouped(value as u64))?;
                } else {
                    write!(costs, " {value:.digits$} |")?;
                }
                if key != "tabrivet" {
                    let p = &c[key][metric];
                    writeln!(
                        paired,
                        "| {title} | {method} | {label} | {value:.digits$} | {:.digits$} | {:+.digits$} | {}/6 |",
                        number(&p["current"])?,
                        number(&p["paired_delta"])?,
                        p["wins"]
                    )?;
                }
            }
            costs.push('\n');
            if key == "tabrivet" {
                continue;
            }
            let a = &w["agreement"][key];
            let outcomes_at_ten = &a["win_tie_loss"];
            writeln!(
                outcomes,
                "| {title} | {method} | {} | {} | {} | {:+.9} |",
                count(&outcomes_at_ten[0])?,
                count(&outcomes_at_ten[1])?,
                count(&outcomes_at_ten[2])?,
                number(&a["ndcg_at_10_delta"])?
            )?;
            write!(agreement, "| {title} | {method} |")?;
            for field in [
                "first_ids",
                "both_empty",
                "same_sets",
                "ordered_lists",
                "same_id_ranks",
                "same_score_ranks",
                "slots",
            ] {
                write!(agreement, " {} |", count(&a[field])?)?;
            }
            agreement.push('\n');
            differences.push((
                method,
                number(&w["queries"])? - number(&a["ordered_lists"])?,
            ));
        }
        ndcg.push(Group { title, bars: means });
        changed.push(Group {
            title,
            bars: differences,
        });
        for (groups, metric) in [
            (&mut builds, "build_ms"),
            (&mut searches, "query_export_ms"),
            (&mut operations, "operation_ms"),
            (&mut peaks, "peak_mib"),
        ] {
            let bars = METHODS
                .into_iter()
                .map(|(key, method)| Ok((method, median(c, key, metric)?)))
                .collect::<Result<_>>()?;
            groups.push(Group { title, bars });
        }
        rankings.push(json!({"name":title,"examples":examples(w)?}));
        clocks.push(json!({"name":title,"catalog":w["catalog"],"costs":c}));
    }
    for (suffix, table) in [
        ("scope", scope),
        ("scores", scores),
        ("cutoffs", cutoffs),
        ("outcomes", outcomes),
        ("agreement", agreement),
        ("costs", costs),
        ("paired", paired),
    ] {
        generated(&format!("design/story-engines-{suffix}.md"), &table, write)?;
    }
    let data =
        json!({"windows":clocks,"order":study["plan"]["order"],"batch":study["plan"]["batch"]});
    generated(
        "design/story-engines-costs.json",
        &format!("{data}\n"),
        write,
    )?;
    generated(
        "design/story-engines-ranks.json",
        &format!("{}\n", json!(rankings)),
        write,
    )?;
    let clock = "Full catalog · 256 queries · six processes";
    Ok(vec![
        (
            "engines-ndcg",
            scaled_panel(
                "NDCG@10",
                "All eligible queries · scale 0–1",
                true,
                5,
                &ndcg,
                1.,
            )?,
        ),
        (
            "engines-changed",
            labeled_panel(
                "Different lists",
                "All queries · order and IDs count",
                "vs TabRivet",
                0,
                &changed,
                0.,
            )?,
        ),
        (
            "engines-build",
            panel("Load and build (ms)", clock, false, 2, &builds)?,
        ),
        (
            "engines-query",
            panel("Search + CSV (ms)", clock, false, 2, &searches)?,
        ),
        (
            "engines-total",
            panel("Operation (ms)", clock, false, 2, &operations)?,
        ),
        (
            "engines-ram",
            panel("Peak RAM (MiB)", clock, false, 3, &peaks)?,
        ),
    ])
}
