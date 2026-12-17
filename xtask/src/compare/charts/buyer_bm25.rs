//! Trace the first match in each list. Equal numbers of buyers reached
//! need not mean the same people were reached.
use super::{
    Group, candidates::count, generated, grouped, intervals, number, paired_rows, panel,
    purchase_tables as tables,
};
use crate::compare::{
    buyer_bm25::{Shopper, reports},
    purchases::POOL,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::path::Path;

const RULES: [(&str, &str); 6] = [
    ("cosine", "Cosine"),
    ("bm25", "BM25"),
    ("votes", "Votes"),
    ("binary", "Binary"),
    ("cosine_text", "Cosine + text"),
    ("bm25_text", "BM25 + text"),
];

#[derive(Default, Clone, Copy, Serialize)]
struct Reach {
    hits: [usize; 2],
    buyers: [usize; 2],
    both: usize,
}

// Resolve titles only for display, after verifying the complete ranked IDs.
fn snap(rows: &[Shopper], write: bool) -> Result<()> {
    let buyer = rows
        .iter()
        .find(|q| q.shopper == 2738)
        .context("missing Snap example")?;
    let lists = [&buyer.lists[0].ids, &buyer.lists[1].ids];
    let names = super::retail_names()?;
    let mut titles = std::collections::BTreeMap::new();
    for &id in lists.into_iter().flatten().chain(&buyer.labels) {
        titles.insert(id, &names[id as usize]);
    }
    let data = json!({
        "shopper":buyer.shopper, "history":buyer.history, "labels":buyer.labels,
        "lists":lists, "titles":titles,
    })
    .to_string();
    ensure!(!data.contains("--") && !data.contains(['<', '>']));
    generated("design/snap.json", &(data + "\n"), write)
}

fn prefixes(rows: &[Shopper], report: &Value, summary: &Value) -> Result<Value> {
    let mut counts = [[Reach::default(); POOL]; 2];
    for q in rows.iter().filter(|q| !q.labels.is_empty()) {
        let mut first = [[POOL; 2]; 2];
        for (arm, list) in q.lists[..2].iter().enumerate() {
            for (rank, id) in list.ids.iter().enumerate() {
                if q.labels.binary_search(id).is_err() {
                    continue;
                }
                let kind = usize::from(q.history.binary_search(id).is_ok());
                let at = &mut counts[kind][rank];
                at.hits[arm] += 1;
                if first[kind][arm] == POOL {
                    first[kind][arm] = rank;
                    at.buyers[arm] += 1;
                }
            }
        }
        // Both lists have reached a buyer at the later of the two first
        // hits. They may be hits on different products.
        for (ranks, [a, b]) in counts.iter_mut().zip(first) {
            if let Some(at) = ranks.get_mut(a.max(b)) {
                at.both += 1;
            }
        }
    }
    let mut out = json!({"products":summary["products"],"buyers":summary["buyers"],"cohort":summary["cohort"]});
    for (kind, mut ranks) in ["new", "repeat"].into_iter().zip(counts) {
        for i in 1..POOL {
            let prev = ranks[i - 1];
            for j in 0..2 {
                ranks[i].hits[j] += prev.hits[j];
                ranks[i].buyers[j] += prev.buyers[j];
            }
            ranks[i].both += prev.both;
        }
        for (cutoff, k) in [10, POOL].into_iter().enumerate() {
            let at = ranks[k - 1];
            for (arm, &(method, _)) in RULES[..2].iter().enumerate() {
                let d = &report["methods"][method]["report"]["at_k"][cutoff];
                ensure!(
                    d["k"] == k
                        && d[format!("{kind}_hits")] == at.hits[arm]
                        && d[format!("groups_with_{kind}_hit")] == at.buyers[arm]
                );
            }
            if kind == "new" {
                let paired = &summary["pairs"]["bm25_minus_cosine"]["all"];
                ensure!(
                    paired["gained_first_new"][cutoff] == at.buyers[1] - at.both
                        && paired["lost_all_new"][cutoff] == at.buyers[0] - at.both
                );
            }
        }
        out[kind] = json!(&ranks[..]);
    }
    Ok(out)
}

fn comparisons(reports: &[Value], cases: &Value, write: bool) -> Result<()> {
    let mut scores = String::from(
        "| Products · shoppers | Rule | NDCG@10 ↑ | MAP@10 ↑ | Recall@50 ↑ | Repeat / new hits@10 | Buyers with new@10 | Repeat / new hits@50 | Buyers with new@50 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut shown = String::from(
        "| Products · shoppers | Rule | Slots filled@10 | Short@10 | Distinct@10 | Slots filled@50 | Short@50 | Distinct@50 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut pairs = String::from(
        "| Products · shoppers | From → To | Metric ↑ | From | To | Paired Δ | 95% interval | Wins / ties / losses |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut changes = String::from(
        "| Products · shoppers | From → To | Gained / lost@10 | Gained / lost@50 | Δ new hits@10 / 50 | Δ repeat hits@10 / 50 |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut slices = String::from(
        "| Products · shoppers | Comparison | Buyers | Metric ↑ | Cosine | BM25 | Paired Δ | 95% interval | Wins / ties / losses |\n| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for i in [2, 3, 0, 1] {
        let case = &cases[i];
        let cohort = if i % 2 == 0 { "All" } else { "Incoming" };
        ensure!(case["cohort"] == cohort.to_lowercase());
        let group = format!("{} · {cohort}", grouped(count(&case["products"])?));
        tables::quality(&reports[i], &group, &RULES, &mut scores, &mut shown)?;
        for (a, b) in [(0, 1), (2, 1), (3, 1), (4, 5)] {
            let (left, from) = RULES[a];
            let (right, to) = RULES[b];
            let columns = format!("{group} | {from} → {to}");
            let effect = &case["pairs"][format!("{right}_minus_{left}")]["all"];
            tables::paired(&mut pairs, &columns, effect)?;
            tables::discovery(&mut changes, &columns, effect)?;
        }
        for (key, name) in [
            ("shorter", "Equal lengths"),
            ("recent", "1–30 days"),
            ("older", ">30 days"),
        ] {
            let row = &case["pairs"]["bm25_minus_cosine"][key];
            tables::paired(
                &mut slices,
                &format!("{group} | {name} | {}", row["buyers"]),
                row,
            )?;
        }
    }
    for (name, table) in [
        ("scores", scores),
        ("exposure", shown),
        ("pairs", pairs),
        ("changes", changes),
        ("slices", slices),
    ] {
        generated(&format!("design/buyer-bm25-{name}.md"), &table, write)?;
    }
    Ok(())
}

fn uncertainty(cases: &Value, first: usize, radius: f64) -> Result<String> {
    let score = |i: usize| &cases[i]["pairs"]["bm25_minus_cosine"]["all"];
    let width = grouped(count(&cases[first]["products"])?);
    intervals::Panel {
        title: &format!("BM25 minus Cosine · {width} products"),
        contrast: &format!("{width} · BM25 − Cosine"),
        radius,
        estimate: "mean_delta",
        metrics: [("ndcg10", "NDCG@10"), ("recall50", "Recall@50")],
        samples: [("All", score(first)), ("Incoming", score(first + 1))],
    }
    .render()
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut viewer = vec![];
    let (reports, effects, costs) = reports(dir, |rows, report, summary| {
        if summary["products"] == 128 && summary["cohort"] == "all" {
            snap(rows, write)?;
        }
        viewer.push(prefixes(rows, report, summary)?);
        Ok(())
    })?;
    let cases = &effects["cases"];
    comparisons(&reports, cases, write)?;
    generated(
        "design/buyer-bm25.json",
        &format!("{}\n", json!(viewer)),
        write,
    )?;
    let mut times = String::from(
        "| Products | Cost ↓ | Cosine | BM25 | Paired Δ | BM25 lower |\n| ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut processes = vec![];
    let mut build = vec![];
    let mut peak = vec![];
    for (i, title) in [(1, "Retail · 2,877 products"), (0, "Retail · 128 products")] {
        let mut row = costs[i].clone();
        let width = grouped(count(&row["products"])?);
        ensure!(
            row["products"] == cases[2 * i]["products"]
                && title == format!("Retail · {width} products")
        );
        let group = |key: &str| -> Result<Group> {
            let v = &row[key];
            Ok(Group {
                title,
                bars: vec![
                    ("Cosine", number(&v["previous"])?),
                    ("BM25", number(&v["current"])?),
                ],
            })
        };
        build.push(group("graph_ms")?);
        peak.push(group("peak_mib")?);
        paired_rows(
            &mut times,
            &row,
            &format!("{width} | "),
            &[
                ("graph_ms", "Build ms", 4),
                ("batch_ms", "Batch ms", 4),
                ("wall_ms", "Wall ms", 4),
                ("peak_bytes", "Exit peak bytes", 0),
                ("peak_mib", "Exit peak MiB", 4),
            ],
        )?;
        row["shoppers"] = cases[2 * i]["shoppers"].clone();
        processes.push(row);
    }
    generated("design/buyer-bm25-costs.md", &times, write)?;
    generated(
        "design/buyer-bm25-costs.json",
        &format!("{}\n", json!(processes)),
        write,
    )?;
    let subtitle = "All shoppers · median of six fresh processes";
    Ok(vec![
        ("buyer-bm25-full", uncertainty(cases, 2, 0.020)?),
        ("buyer-bm25-small", uncertainty(cases, 0, 0.050)?),
        (
            "buyer-bm25-build",
            panel("Build (ms)", subtitle, false, 3, &build)?,
        ),
        (
            "buyer-bm25-peak",
            panel("Peak RSS (MiB)", subtitle, false, 3, &peak)?,
        ),
    ])
}
