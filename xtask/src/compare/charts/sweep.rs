//! The interactive comparison, fallback tables and figures share the same
//! frozen validation reports. Graph storage is local to a single limit;
//! process time and peak RAM cover a sweep through all five.
use super::{
    Group,
    candidates::{count, matrix},
    generated, panel, related, scaled_panel,
};
use crate::compare::{read_json, sweep::comparisons};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt::Write, path::Path};

// Step 7 of the lesson exports two orders for each pool. Match the raw
// results to the sweep and the two prior cosine runs to the same model.
fn lesson(dir: &Path, graphs: &mut [Value], write: bool) -> Result<()> {
    let previous = read_json(&dir.join("native-related.json"))?;
    let mut display = BTreeMap::new();
    for record in csv::Reader::from_path(dir.join("notebook-links.csv"))?.deserialize() {
        let (method, links, order, ndcg, shown): (String, u64, String, f64, u64) = record?;
        ensure!(
            (0.0..=1.0).contains(&ndcg)
                && (1..=128).contains(&shown)
                && display
                    .insert((method, links, order), (ndcg, shown))
                    .is_none(),
            "invalid lesson 15 display"
        );
    }
    let mut table = String::from(
        "| Pool | Links | Raw NDCG@10 ↑ | RankNet NDCG@10 ↑ | Distinct@10 before → after |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    for graph in graphs {
        let method = graph["method"]
            .as_str()
            .context("missing graph")?
            .to_owned();
        for step in graph["steps"].as_array_mut().context("missing limits")? {
            let k = count(&step["links"])?;
            let mut lookup = |order: &str| {
                display
                    .remove(&(method.clone(), k, order.into()))
                    .context("missing lesson 15 display")
            };
            let (raw, base) = lookup("raw")?;
            let (ranked, shown) = lookup("RankNet")?;
            ensure!(
                step["ndcg"] == raw && step["distinct"] == base,
                "lesson 15 used a different pool"
            );
            if method == "Cosine" && matches!(k, 10 | 50) {
                let old = &previous["compact_rerank"][usize::from(k == 50)];
                ensure!(
                    old["neighbors"] == k && old["ranking"]["validation"]["ndcg_at_10"] == ranked,
                    "different RankNet score"
                );
            }
            step["ranked"] = json!(ranked);
            step["ranked_distinct"] = json!(shown);
            writeln!(
                table,
                "| {method} | {k} | {raw:.5} | {ranked:.5} | {base} → {shown} |"
            )?;
        }
    }
    ensure!(display.is_empty(), "extra display rows");
    generated("design/graph-lesson.md", &table, write)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let cases = comparisons(dir, true)?;
    let mut scores = String::from(
        "| Products | Graph | Links | CSR bytes ↓ | Candidates | Recall@50 ↑ | NDCG@10 ↑ | Distinct@10 |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = String::from(
        "| Products | Graph | Graph ms ↓ | Wall ms ↓ | Paired Δ ms ↓ | Faster | Peak MiB ↓ |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut explorer = vec![];
    let mut recall = vec![];
    let mut ndcg = vec![];
    let mut wall = vec![];
    let mut peak = vec![];
    let labels = [
        "128 products · cosine",
        "128 products · votes",
        "2,877 products · cosine",
        "2,877 products · votes",
    ];
    for (i, case) in cases.iter().enumerate() {
        let (width, users, buyers, purchases) = if i < 2 {
            (128, 2920, 1161, 9215)
        } else {
            (2877, 3138, 1290, 33459)
        };
        let name = ["Cosine", "Votes"][i % 2];
        let mut pool = Group {
            title: name,
            bars: vec![],
        };
        let mut early = Group {
            title: name,
            bars: vec![],
        };
        let mut steps = vec![];
        let rows = case.report["steps"].as_array().context("missing sweep")?;
        for (step, label) in rows
            .iter()
            .zip(["50 links", "20 links", "10 links", "5 links", "1 link"])
        {
            let links = count(&step["links"])?;
            matrix(&step["graph"], width, width)?;
            matrix(&step["candidates"], users, width)?;
            let bytes = count(&step["graph"]["sparse_bytes"])?;
            let candidates = count(&step["candidates"]["nonzero"])?;
            let v = &step["validation"];
            related::ranking(v, users, buyers, purchases, &[10, 50])?;
            let found = v["at_k"][1]["recall"].as_f64().context("missing recall")?;
            let order = v["ndcg_at_10"].as_f64().context("missing NDCG")?;
            let shown = count(&step["exposure"][0]["distinct_items"])?;
            ensure!(
                shown <= width
                    && step["exposure"][0]["k"] == 10
                    && step["exposure"][1]["returned"] == candidates
                    && candidates <= 50 * users,
                "unexpected exposure"
            );
            writeln!(
                scores,
                "| {width} | {name} | {links} | {bytes} | {candidates} | {:.2}% | {order:.5} | {shown} |",
                100. * found
            )?;
            steps.push(json!({
                "links":links, "bytes":bytes, "candidates":candidates,
                "recall":found, "ndcg":order, "distinct":shown
            }));
            pool.bars.push((label, 100. * found));
            early.bars.push((label, order));
        }
        if i >= 2 {
            recall.push(pool);
            ndcg.push(early);
        }
        explorer.push(json!({"products":width, "method":name, "steps":steps}));
        let [a, b] = case.graph_ms;
        let [c, d] = case.wall_ms;
        let [Some(e), Some(f)] = case.peak_mib else {
            anyhow::bail!("missing peak readings for {}", labels[i]);
        };
        writeln!(
            times,
            "| {width} | {name} | {a:.2} → {b:.2} | {c:.2} → {d:.2} | {:+.2} | {}/6 | {e:.2} → {f:.2} |",
            case.change_ms, case.faster
        )?;
        let pair = |x, y| Group {
            title: labels[i],
            bars: vec![("Rebuild", x), ("Reuse", y)],
        };
        wall.push(pair(c, d));
        peak.push(pair(e, f));
    }
    lesson(dir, &mut explorer[..2], write)?;
    generated("design/graph-scores.md", &scores, write)?;
    generated("design/graph-times.md", &times, write)?;
    generated(
        "design/graph-sweep.json",
        &format!("{}\n", json!(explorer)),
        write,
    )?;
    let data = "2,877 products · August–September";
    let scope = "All five limits · median of six processes";
    Ok(vec![
        (
            "graph-recall",
            scaled_panel("Recall@50 (%)", data, true, 2, &recall, 100.)?,
        ),
        (
            "graph-ndcg",
            scaled_panel("Raw NDCG@10", data, true, 5, &ndcg, 1.)?,
        ),
        (
            "graph-wall",
            panel("Wall time (ms)", scope, false, 2, &wall)?,
        ),
        (
            "graph-peak",
            panel("Peak RAM (MiB)", scope, false, 2, &peak)?,
        ),
    ])
}
