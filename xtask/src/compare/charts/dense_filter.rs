//! Show what a deeper list adds, then account for each policy's costs.
use super::{Group, generated, grouped, list, number, panel, shopper};
use crate::compare::dense_filter;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn bars(title: &'static str, a: f64, b: f64) -> Group {
    Group {
        title,
        bars: vec![("After", a), ("Within", b)],
    }
}

fn count(v: &Value) -> Result<String> {
    Ok(grouped(v.as_u64().context("missing purchase count")?))
}

fn examples(october: &Value, write: bool) -> Result<()> {
    let shoppers = &october["examples"];
    let mut extra = Vec::new();
    let mut recall = Vec::new();
    for q in list(&october["quality"])? {
        let new_hits = &q["extra_hits_by_rank"];
        let total = list(new_hits)?
            .iter()
            .map(|v| v.as_u64())
            .sum::<Option<u64>>();
        ensure!(
            list(new_hits)?.len() == 50
                && total.is_some_and(|n| q["after"]["hits"]
                    .as_u64()
                    .and_then(|h| h.checked_add(n))
                    == q["within"]["hits"].as_u64()),
            "extra purchases do not account for the entire change"
        );
        extra.push(new_hits);
        let depths = &q["display_recall"];
        ensure!(
            list(depths)?.len() == 50
                && depths[49] == json!([q["after"]["recall_50"], q["within"]["recall_50"]]),
            "displayed recall does not reach the complete list scores"
        );
        recall.push(depths);
    }
    // The worked example follows the same product across two precisions.
    let bag = |p: usize, rank: usize| &shoppers[0]["rankings"][p]["items"][rank - 1];
    ensure!(
        list(shoppers)?.len() == 4
            && shoppers[0]["shopper"] == 0
            && [bag(0, 38), bag(1, 39)]
                .iter()
                .all(|hit| hit[0] == 1215 && hit[1] == true),
        "changed October examples"
    );
    for shopper in list(shoppers)? {
        for ranking in list(&shopper["rankings"])? {
            let shared = ranking["shared"].as_u64().context("missing prefix")? as usize;
            ensure!(
                shared > 0
                    && list(&ranking["items"])?
                        .iter()
                        .skip(shared)
                        .any(|hit| hit[1] == true),
                "example needs both a shared result and a new hit"
            );
        }
    }
    let viewer =
        json!({"shoppers":shoppers,"buyers":october["buyers"],"extra":extra,"recall":recall});
    generated(
        "design/dense-filter-ranks.json",
        &format!("{viewer}\n"),
        write,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = dense_filter::replay(dir, false)?;
    let mut scores = String::from(
        "| Window · index | Metric ↑ | After | Within | Δ | Paired 95% interval | Better / tied / worse |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut lists = String::from(
        "| Window · index | Results | Empty ↓ | Short ↓ | Zero scores | Distinct products ↑ | Hits ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut checks = String::from(
        "| Window · index | Recall: positive scores ↑ | Recall: eligible labels ↑ | Precision@50 ↑ |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut costs = shopper::table("Index", "After", "Within");
    let (mut recall, mut ndcg) = (vec![], vec![]);
    let (mut warm, mut tail, mut peaks, mut sizes) = (vec![], vec![], vec![], vec![]);
    let mut viewer = vec![];
    let names = [
        ["Aug–Sep · Float32", "Aug–Sep · Int8"],
        ["Oct–Nov · Float32", "Oct–Nov · Int8"],
    ];
    for (w, row) in names.into_iter().enumerate() {
        let case = &report["cases"][w];
        for (p, name) in row.into_iter().enumerate() {
            let q = &case["quality"][p];
            for (key, label, groups) in [
                ("recall_50", "Recall@50", &mut recall),
                ("ndcg_10", "NDCG@10", &mut ndcg),
            ] {
                let a = number(&q["after"][key])?;
                let b = number(&q["within"][key])?;
                groups.push(bars(name, a, b));
                let d = &q[key];
                writeln!(
                    scores,
                    "| {name} | {label} | {a:.6} | {b:.6} | {:+.6} | [{:+.6}, {:+.6}] | {} / {} / {} |",
                    number(&d["delta"])?,
                    number(&d["interval"][0])?,
                    number(&d["interval"][1])?,
                    count(&d["wins"])?,
                    count(&d["ties"])?,
                    count(&d["losses"])?
                )?;
            }
            write!(lists, "| {name} |")?;
            for key in [
                "matches",
                "empty",
                "short",
                "zero_scores",
                "distinct",
                "hits",
            ] {
                write!(
                    lists,
                    " {} → {} |",
                    count(&q["after"][key])?,
                    count(&q["within"][key])?
                )?;
            }
            writeln!(lists)?;
            write!(checks, "| {name} |")?;
            for key in ["positive_recall", "eligible_recall", "precision_50"] {
                write!(
                    checks,
                    " {:.6} → {:.6} |",
                    number(&q["after"][key])?,
                    number(&q["within"][key])?
                )?;
            }
            writeln!(checks)?;
        }
    }
    let october = &report["cases"][1];
    examples(october, write)?;
    for (p, name) in ["Float32", "Int8"].into_iter().enumerate() {
        let bytes = &october["outputs"][p][0]["index_bytes"];
        sizes.push((name, number(bytes)? / 1_048_576.));
        let mut m = report["timings"][p]["measurements"].clone();
        shopper::append(
            &mut costs,
            name,
            &m,
            shopper::Call::Index("Index and ID setup ms ↓"),
        )?;
        for (key, scale, groups) in [
            ("warm_ns", 1e-6, &mut warm),
            ("p99_ns", 1e-6, &mut tail),
            ("peak_mib", 1., &mut peaks),
        ] {
            if key == "peak_mib" && m[key].is_null() {
                groups.push(Group {
                    title: ["Float32 · peak unavailable", "Int8 · peak unavailable"][p],
                    bars: vec![],
                });
                continue;
            }
            groups.push(bars(
                name,
                number(&m[key]["previous"])? * scale,
                number(&m[key]["current"])? * scale,
            ));
        }
        m["name"] = name.into();
        m["index_bytes"] = bytes.clone();
        viewer.push(m);
    }
    for (suffix, table) in [
        ("scores", scores),
        ("lists", lists),
        ("checks", checks),
        ("costs", costs),
    ] {
        generated(&format!("design/dense-filter-{suffix}.md"), &table, write)?;
    }
    generated(
        "design/dense-filter-costs.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let buyers = "Buyer mean · all later purchases count";
    let clock = "Six pairs · 3,602 shoppers per process";
    Ok(vec![
        (
            "dense-filter-recall",
            panel("Recall@50", buyers, true, 5, &recall)?,
        ),
        (
            "dense-filter-ndcg",
            panel("NDCG@10", buyers, true, 5, &ndcg)?,
        ),
        (
            "dense-filter-warm",
            panel("Warm call (ms)", clock, false, 3, &warm)?,
        ),
        (
            "dense-filter-p99",
            panel("Shopper p99 (ms)", clock, false, 3, &tail)?,
        ),
        (
            "dense-filter-ram",
            panel(
                "Peak RAM (MiB)",
                "Throughput processes · through exit",
                false,
                3,
                &peaks,
            )?,
        ),
        (
            "dense-filter-index",
            panel(
                "Index (MiB)",
                "Both policies · coordinates and norms",
                false,
                3,
                &[Group {
                    title: "2,877 products × 1,808 columns",
                    bars: sizes,
                }],
            )?,
        ),
    ])
}
