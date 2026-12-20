//! Per-pass counters and per-process peaks use different denominators.
use super::{Group, class_session::route, generated, grouped, list, number, panel};
use crate::compare::paired::ensemble::categories;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fmt::Write, path::Path};

fn pair(title: &'static str, values: &Value, divisor: f64) -> Result<Group> {
    Ok(Group {
        title,
        bars: vec![
            ("Scratch", number(&values[0])? / divisor),
            ("Active IDs", number(&values[1])? / divisor),
        ],
    })
}

fn count(v: &Value) -> Result<String> {
    Ok(grouped(v.as_u64().context("missing count")?))
}

fn table(inputs: &[Value], rows: &[Value], write: bool) -> Result<()> {
    let mut text = String::new();
    for model in inputs {
        writeln!(
            text,
            "**{} buckets · {} fitted columns**\n",
            count(&model["buckets"])?,
            count(&model["columns"])?
        )?;
        text.push_str("| Prediction | Input · batch | Calls | Allocated bytes ↓ | Requests ↓ | Largest answer (B) ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n");
        for c in rows.iter().filter(|c| c["buckets"] == model["buckets"]) {
            let output = match c["output"].as_str() {
                Some("mean") => "Mean",
                Some("top") => "Top 1",
                Some("member") => "Member 1",
                _ => anyhow::bail!("unknown prediction"),
            };
            let change = |key: &str| -> Result<String> {
                Ok(format!("{} → {}", count(&c[key][0])?, count(&c[key][1])?))
            };
            ensure!(c["max_answer_bytes"][0] == c["max_answer_bytes"][1]);
            writeln!(
                text,
                "| {output} | {} · {} | {} | {} | {} | {} |",
                route(c)?,
                c["batch"],
                count(&c["calls"])?,
                change("allocated_bytes")?,
                change("requests")?,
                count(&c["max_answer_bytes"][0])?
            )?;
        }
        text.push('\n');
    }
    text.pop();
    generated("design/shared-categories.md", &text, write)?;
    generated(
        "design/shared-categories.json",
        &format!("{}\n", serde_json::to_string(rows)?),
        write,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = categories::verified(dir)?;
    ensure!(
        report["qualified"] == true,
        "shared category allocation decision changed"
    );
    let inputs = list(&report["inputs"])?;
    let rows = list(&report["cases"])?;
    table(inputs, rows, write)?;
    let mean = |buckets: u64, route: &str, batch: u64| {
        rows.iter()
            .find(|c| {
                c["buckets"] == buckets
                    && c["output"] == "mean"
                    && c["route"] == route
                    && c["batch"] == batch
            })
            .context("missing repeat purchase request")
    };
    let mut direct = Vec::new();
    let mut peaks = Vec::new();
    let mut loss = Vec::new();
    for (input, title) in inputs
        .iter()
        .zip(["128 buckets", "256 buckets", "4,096 buckets"])
    {
        let row = mean(input["buckets"].as_u64().context("buckets")?, "row", 1)?;
        direct.push(pair(title, &row["allocated_bytes"], 1_048_576.)?);
        peaks.push(pair(title, &input["peak_rss_bytes"], 1_048_576.)?);
        loss.push(Group {
            title,
            bars: vec![
                ("Mean", number(&input["quality"]["mean"]["log_loss"])?),
                ("Member 1", number(&input["quality"]["member"]["log_loss"])?),
            ],
        });
    }
    let mut bytes = Vec::new();
    let mut requests = Vec::new();
    let mut answer = Vec::new();
    for (batch, title) in [(1, "Rows · 1"), (32, "Rows · 32"), (512, "Rows · 512")] {
        let row = mean(256, "rows", batch)?;
        bytes.push(pair(title, &row["allocated_bytes"], 1_048_576.)?);
        requests.push(pair(title, &row["requests"], 1.)?);
        answer.push(pair(title, &row["max_answer_bytes"], 1.)?);
    }
    let subtitle = "Mean · 256 buckets · 30,946 pairs";
    Ok(vec![
        (
            "shared-categories-direct",
            panel(
                "Allocated MiB",
                "Direct mean · 30,946 calls",
                false,
                3,
                &direct,
            )?,
        ),
        (
            "shared-categories-peak",
            panel(
                "Peak RAM (MiB)",
                "One process per model and build",
                false,
                3,
                &peaks,
            )?,
        ),
        (
            "shared-categories-loss",
            panel(
                "Log loss",
                "Validation · same scores on both builds",
                false,
                4,
                &loss,
            )?,
        ),
        (
            "shared-categories-bytes",
            panel("Allocated MiB", subtitle, false, 3, &bytes)?,
        ),
        (
            "shared-categories-requests",
            panel("Heap requests", subtitle, false, 0, &requests)?,
        ),
        (
            "shared-categories-answer",
            panel(
                "Answer bytes",
                "Largest call · mean · 256 buckets",
                false,
                0,
                &answer,
            )?,
        ),
    ])
}
