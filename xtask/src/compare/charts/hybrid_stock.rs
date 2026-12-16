//! Measure the effect of stock on rankings separately from serving costs.
use super::{Group, call_tables::Tables, generated, grouped, number, panel};
use crate::compare::hybrid_stock;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut outcomes = String::from(
        "| Window · products | Metric ↑ | After | Within | Δ | 95% interval for Δ | Better / tied / worse |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut matched = String::from(
        "| Window · products | After recall ↑ | Within recall ↑ | Δ | 95% interval for Δ | Better / tied / worse |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut scope = String::from(
        "| Window · products | Buyers / shoppers | Available and unseen / all purchases | Available products |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut exposure = String::from(
        "| Window · products | Displayed | Empty ↓ | Short ↓ | Distinct products ↑ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut warm = String::from(
        "| Products | ns/shopper ↓ | Paired Δ ns | Change | Faster | Shoppers/s ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut sizes = String::from(
        "| Products | Index bytes | ID bytes | Caller bytes ↓ | Exit peak bytes ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = Tables::new();
    let (mut ndcg, mut recall, mut means, mut tails, mut peaks, mut scratch) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut viewer = vec![];
    let mut examples = vec![];
    let count = |v: &Value| -> Result<_> { Ok(grouped(v.as_u64().context("missing count")?)) };
    for row in hybrid_stock::summaries(data)? {
        let title = match (row.cutoff, row.items) {
            (243, 128) => "Aug–Sep · 128",
            (243, 2877) => "Aug–Sep · 2,877",
            (304, 128) => "Oct–Nov · 128",
            (304, 2877) => "Oct–Nov · 2,877",
            _ => anyhow::bail!("unknown purchase window"),
        };
        let group = |[a, b]: [f64; 2]| Group {
            title,
            bars: vec![("After", a), ("Within", b)],
        };
        let q = &row.quality;
        let available = row.items.div_ceil(4);
        writeln!(
            scope,
            "| {title} | {} / {} | {} / {} | {available} |",
            count(&q["buyers"])?,
            count(&q["shoppers"])?,
            count(&q["available_unseen"])?,
            count(&q["positives"])?
        )?;
        for (key, metric, groups) in [
            ("ndcg_10", "NDCG@10", Some(&mut ndcg)),
            ("recall_50", "Recall@50", Some(&mut recall)),
            ("matched_recall", "", None),
        ] {
            let pair = [number(&q["after"][key])?, number(&q["within"][key])?];
            let table = if let Some(groups) = groups {
                groups.push(group(pair));
                write!(outcomes, "| {title} | {metric} ")?;
                &mut outcomes
            } else {
                write!(matched, "| {title} ")?;
                &mut matched
            };
            let d = &q[key];
            writeln!(
                table,
                "| {:.6} | {:.6} | {:+.6} | [{:+.6}, {:+.6}] | {} / {} / {} |",
                pair[0],
                pair[1],
                number(&d["delta"])?,
                number(&d["interval"][0])?,
                number(&d["interval"][1])?,
                count(&d["wins"])?,
                count(&d["ties"])?,
                count(&d["losses"])?
            )?;
        }
        let counts = |key: &str| -> Result<_> {
            Ok(format!(
                "{} → {}",
                count(&q["after"][key])?,
                count(&q["within"][key])?
            ))
        };
        writeln!(
            exposure,
            "| {title} | {} | {} | {} | {} |",
            counts("matches")?,
            counts("empty")?,
            counts("short")?,
            counts("distinct")?
        )?;
        let primary = row.items == 2877 && row.cutoff == 304;
        let mut example = row.examples.clone();
        ensure!(
            example["examples"]
                .as_array()
                .is_some_and(|cases| { cases.len() == 3 && cases.iter().all(Value::is_object) }),
            "missing a buyer example for {title}"
        );
        example["name"] = title.into();
        example["primary"] = primary.into();
        examples.push(example);

        let Some(s) = &row.stats else {
            continue;
        };
        let buffers = row.buffers.context("missing caller capacities")?;
        let [a, b] = s.mean_ns();
        let [x, y] = s
            .calls_per_second
            .map(|r| grouped(r.round_ties_even() as u64));
        writeln!(
            warm,
            "| {title} | {a:.1} → {b:.1} | {:+.1} | {:+.2}% | {}/6 | {x} → {y} |",
            s.delta_ns(),
            s.change_percent(),
            s.time.faster
        )?;
        let rss = times.add(title, s)?;
        let pair = |values: [usize; 2]| values.map(|n| grouped(n as u64)).join(" → ");
        writeln!(
            sizes,
            "| {title} | {} | {} | {} | {} |",
            grouped(row.index_bytes as u64),
            grouped(row.id_bytes() as u64),
            pair(buffers),
            pair(rss.map(|n| (n * 1_048_576.) as usize))
        )?;
        means.push(group([a / 1000., b / 1000.]));
        tails.push(group(s.latency_ns.map(|q| q[2] / 1000.)));
        peaks.push(group(rss));
        scratch.push(group(buffers.map(|b| b as f64 / 1024.)));
        let mut record = row.measurements().context("missing stock clocks")?;
        record["name"] = title.into();
        record["primary"] = primary.into();
        record["available"] = available.into();
        record["buffers"] = json!(buffers);
        viewer.push(record);
    }
    ensure!(
        viewer.len() == 2 && examples.len() == 4,
        "incomplete hybrid stock data"
    );
    times.generate("hybrid-stock", write)?;
    for (suffix, table) in [
        ("scores", outcomes),
        ("matched", matched),
        ("scope", scope),
        ("lists", exposure),
        ("warm", warm),
        ("bytes", sizes),
    ] {
        generated(&format!("design/hybrid-stock-{suffix}.md"), &table, write)?;
    }
    for (suffix, records) in [("costs", viewer), ("examples", examples)] {
        generated(
            &format!("design/hybrid-stock-{suffix}.json"),
            &format!("{}\n", json!(records)),
            write,
        )?;
    }
    let quality = "Returning buyers · all purchases count";
    let clock = "Different lists · six fresh processes";
    Ok(vec![
        ("stock-ndcg", panel("NDCG@10", quality, true, 5, &ndcg)?),
        (
            "stock-recall",
            panel("Recall@50", quality, true, 5, &recall)?,
        ),
        (
            "stock-warm",
            panel("Warm shopper (µs)", clock, false, 2, &means)?,
        ),
        (
            "stock-p99",
            panel("Shopper p99 (µs)", clock, false, 2, &tails)?,
        ),
        (
            "stock-buffers",
            panel(
                "Caller (KiB)",
                "Session and output · excludes ID list",
                false,
                2,
                &scratch,
            )?,
        ),
        (
            "stock-ram",
            panel("Peak RAM (MiB)", clock, false, 3, &peaks)?,
        ),
    ])
}
