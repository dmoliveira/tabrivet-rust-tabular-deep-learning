//! Compare each query with Count on the same shoppers. Keep the two
//! designs separate: incoming shoppers use a different reference graph.
use super::{
    Group, candidates::count, generated, grouped, intervals, number, panel,
    purchase_tables as tables,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

const RULES: [(&str, &str); 4] = [
    ("count", "Count"),
    ("both", "Both"),
    ("text", "Text"),
    ("buyers", "Buyers"),
];

fn intervals(cases: &Value, rule: &str, contrast: &str) -> Result<String> {
    let key = format!("{rule}_minus_count");
    intervals::Panel {
        title: &format!("{contrast} by catalog size, all shoppers"),
        contrast,
        radius: 0.020,
        estimate: "mean_delta",
        metrics: [("ndcg10", "NDCG@10"), ("recall50", "Recall@50")],
        samples: [
            ("2,877", &cases[2]["pairs"][&key]["all"]),
            ("128", &cases[0]["pairs"][&key]["all"]),
        ],
    }
    .render()
}

fn medians(costs: &Value, rule: &str, field: &str) -> Result<[f64; 2]> {
    let r = &costs[rule][field];
    Ok([number(&r["count"]["median"])?, number(&r[rule]["median"])?])
}

fn cost_group(title: &'static str, costs: &Value, field: &str) -> Result<Group> {
    let mut bars = vec![];
    for (rule, label) in &RULES[1..] {
        let [count, candidate] = medians(costs, rule, field)?;
        if bars.is_empty() {
            bars.push(("Count", count));
        }
        ensure!(bars[0].1 == count, "changed Count baseline");
        bars.push((*label, candidate));
    }
    Ok(Group { title, bars })
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (reports, summary) = crate::compare::hybrid_age::reports(dir)?;
    let cases = &summary["cases"];
    let mut scores = String::from(
        "| Products · shoppers | Rule | NDCG@10 ↑ | Recall@50 ↑ | Repeat / new hits@10 | Buyers with new@10 | Repeat / new hits@50 | Buyers with new@50 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut shown = String::from(
        "| Products · shoppers | Rule | Slots filled@10 | Short@10 | Distinct@10 | Slots filled@50 | Short@50 | Distinct@50 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut pairs = String::from(
        "| Products · shoppers | Rule | Metric ↑ | Count | With age | Paired Δ | 95% interval | Wins / ties / losses |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut gaps = String::from(
        "| Products · shoppers | Last purchase | Buyers | Metric ↑ | Count | Both | Paired Δ | 95% interval | Wins / ties / losses |\n| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut changes = String::from(
        "| Products · shoppers | Rule | Gained / lost@10 | Gained / lost@50 | Δ new hits@10 / 50 | Δ repeat hits@10 / 50 |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = RULES[1..].iter().map(|(_, label)| format!(
        "| Products · shoppers | Cost ↓ | Count [min, max] | {label} [min, max] | Paired Δ [min, max] | Paired Δ % | Lower |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    )).collect::<Vec<_>>();
    let mut data = vec![];
    let mut memory = vec![];
    let mut latency = vec![];
    for (start, title) in [(2, "2,877 products"), (0, "128 products")] {
        let width = count(&cases[start]["products"])?;
        ensure!(title == format!("{} products", grouped(width)));
        let all = &cases[start]["costs"];
        memory.push(cost_group(title, all, "peak_mib")?);
        latency.push(cost_group(title, all, "p95_us")?);
        let mut viewer = json!({"products":width});
        for (i, cohort, label) in [(start, "all", "All"), (start + 1, "incoming", "Incoming")] {
            let case = &cases[i];
            let both = &case["pairs"]["both_minus_count"];
            ensure!(case["products"] == width && case["cohort"] == cohort);
            ensure!(case["different_lengths"] == 0 && both["all"] == both["shorter"]);
            let group = format!("{} · {label}", grouped(width));
            tables::quality(&reports[i], &group, &RULES, &mut scores, &mut shown)?;
            for (slice, gap) in [("recent", "1–30 days"), ("older", ">30 days")] {
                let p = &both[slice];
                tables::paired(&mut gaps, &format!("{group} | {gap} | {}", p["buyers"]), p)?;
            }
            for (&(rule, name), table) in RULES[1..].iter().zip(&mut times) {
                let columns = format!("{group} | {name}");
                let row = &case["pairs"][format!("{rule}_minus_count")]["all"];
                tables::paired(&mut pairs, &columns, row)?;
                tables::discovery(&mut changes, &columns, row)?;
                let costs = &case["costs"];
                tables::costs(
                    table,
                    &group,
                    &costs[rule],
                    rule,
                    8,
                    ("build_ms", "Build ms"),
                )?;
                viewer[cohort][rule] = row.clone();
                let v = &mut viewer[cohort][rule];
                v["shoppers"] = case["shoppers"].clone();
                for key in ["wall_ms", "peak_mib", "p95_us"] {
                    // Match the SVG and tables at half-nanosecond medians.
                    // Intl rounds the shortest decimal, not the original f64.
                    v[key] = json!(medians(costs, rule, key)?.map(|x| format!("{x:.3}")));
                }
            }
        }
        data.push(viewer);
    }
    for (name, table) in [
        ("scores", scores),
        ("exposure", shown),
        ("pairs", pairs),
        ("gaps", gaps),
        ("changes", changes),
    ] {
        generated(&format!("design/hybrid-age-{name}.md"), &table, write)?;
    }
    for ((rule, _), table) in RULES[1..].iter().zip(times) {
        generated(&format!("design/hybrid-age-times-{rule}.md"), &table, write)?;
    }
    generated(
        "design/hybrid-age.json",
        &format!("{}\n", json!(data)),
        write,
    )?;
    Ok(vec![
        ("hybrid-age-both", intervals(cases, "both", "Both − Count")?),
        ("hybrid-age-text", intervals(cases, "text", "Text − Count")?),
        (
            "hybrid-age-peak",
            panel(
                "Peak RAM (MiB)",
                "Batch · median of 8 processes · all shoppers",
                false,
                3,
                &memory,
            )?,
        ),
        (
            "hybrid-age-p95",
            panel(
                "Warm p95 (µs)",
                "One call · median of 8 processes · all shoppers",
                false,
                3,
                &latency,
            )?,
        ),
    ])
}
