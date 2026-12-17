//! Check the quickstart's newly trained fits against the queue exercise,
//! which the charts task reconstructs from archived CSV probabilities.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

pub(super) fn check(report: &Value, dir: &Path) -> Result<()> {
    let data: Value = serde_json::from_slice(&fs::read("design/ensemble-queues.json")?)?;
    let metrics = &report["metrics"];
    let groups = metrics["groups"]
        .as_array()
        .context("missing inbox groups")?;
    let all = &metrics["overall"]["review"];
    let budgets = all["budgets"].as_array().context("missing budgets")?;
    ensure!(
        report["member_sha256"]
            .as_array()
            .is_some_and(|a| a.len() == 3)
            && report["rows"] == 875
            && all["positives"] == 333
            && groups.len() == 81
            && budgets.len() == 6
            && fs::read(dir.join("inbox/budgets.svg"))?
                == fs::read("docs/assets/ensemble-review.svg")?,
        "changed Spambase ensemble or review chart"
    );
    let count = |v: &Value| v.as_u64().context("missing queue count");
    for (i, percent) in [1, 5, 10, 20, 50, 100].into_iter().enumerate() {
        let mut total = [0; 3];
        let mut active = 0;
        let mut expected = 0.;
        for group in groups {
            let b = &group["scores"]["review"]["budgets"][i];
            ensure!(b["percent"] == percent);
            active += usize::from(count(&b["reviewed"])? > 0);
            for (sum, field) in total
                .iter_mut()
                .zip(["reviewed", "min_positives", "max_positives"])
            {
                *sum += count(&b[field])?;
            }
            expected += b["expected_positives"].as_f64().context("missing hits")?;
        }
        let b = &budgets[i];
        let separate = json!({"active":active,"total":{"reviewed":total[0],
            "min":total[1],"max":total[2],"mean":expected}});
        let pooled = json!({"reviewed":b["reviewed"],"min":b["min_positives"],
            "max":b["max_positives"],"mean":b["expected_positives"]});
        ensure!(
            b["percent"] == percent
                && separate == data["separate"][percent - 1]
                && pooled == data["pooled"]["budgets"][percent - 1],
            "changed pooled or separate queues at {percent}%"
        );
    }
    println!("Spambase: checked six pooled budgets, totals across 81 groups and budgets.svg");
    Ok(())
}

pub(super) fn example(dir: &Path) -> Result<()> {
    let bin = crate::artifact("ensemble_review", &["--no-default-features"])?;
    let output = Command::new(bin)
        .arg(dir.join("inbox/trial-001"))
        .output()?;
    ensure!(
        output.status.success(),
        "ensemble_review: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::str::from_utf8(&output.stdout)?.replace("\r\n", "\n");
    ensure!(
        text.lines().count() == 2
            && fs::read_to_string("docs/ensemble-review.md")?
                .contains(&format!("```text\n{text}```")),
        "changed Rust queue example: {text}"
    );
    Ok(())
}
