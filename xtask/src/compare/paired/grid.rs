//! Reproduce the six predeclared validation designs per binary task. Each
//! design receives the same three seeds. Test rows never enter this command.
use super::{Args, SEEDS, Suite, run};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::path::PathBuf;

pub(in crate::compare) const GRID: Suite = Suite {
    name: "review-grid",
    audited: "c287103563e7d16aab57d74603e8c3f1373020ced5077afae14ec2357db86b97",
    cases: &[
        ("spam", "full.yaml", 2),
        ("spam", "narrow.yaml", 2),
        ("spam", "wide.yaml", 2),
        ("spam", "drop05.yaml", 2),
        ("spam", "classifier.yaml", 2),
        ("spam", "restricted.yaml", 2),
        ("bank", "days-calendar.yaml", 2),
        ("bank", "calendar.yaml", 2),
        ("bank", "flag-calendar.yaml", 2),
        ("bank", "days.yaml", 2),
        ("bank", "classifier.yaml", 2),
        ("bank", "flag.yaml", 2),
    ],
};

pub fn compare(archive: Option<PathBuf>) -> Result<()> {
    run(
        Args {
            xgboost: None,
            include_test: false,
            dataset: None,
            archive,
        },
        GRID,
    )
}

// Make each change against the bundled YAML. Fail rather than silently
// benchmarking a duplicate if a column or setting was renamed.
pub(super) fn config(name: &str, recipe: &str, original: &str) -> Result<String> {
    let mut text = original.to_owned();
    let mut change = |from: &str, to: &str| -> Result<()> {
        ensure!(
            text.matches(from).count() == 1,
            "unexpected {name} recipe: {from}"
        );
        text = text.replace(from, to);
        Ok(())
    };
    match name {
        "spam" => {
            if recipe == "drop05.yaml" {
                change("dropout: 0.10", "dropout: 0.05")?;
            } else {
                change("  dropout: 0.10\n", "")?;
                match recipe {
                    "full.yaml" => {}
                    "narrow.yaml" => change("width: 48", "width: 24")?,
                    "wide.yaml" => change("width: 48", "width: 96")?,
                    "restricted.yaml" => {
                        for word in [
                            "hp", "hpl", "george", "650", "lab", "labs", "telnet", "857", "415",
                            "85", "1999", "cs", "edu",
                        ] {
                            change(&format!("word_freq_{word},"), "")?;
                        }
                    }
                    _ => anyhow::bail!("unknown message design"),
                }
            }
        }
        "bank" => {
            if recipe.contains("calendar") {
                change("contact, poutcome", "contact, month, day_of_week, poutcome")?;
            }
            if recipe.starts_with("days") {
                change(
                    "prior_calls, previous",
                    "prior_calls, pdays_known, pdays_or_zero, previous",
                )?;
            } else if recipe.starts_with("flag") {
                change("poutcome]", "poutcome, pdays_known]")?;
            } else {
                ensure!(recipe == "calendar.yaml", "unknown contact design");
            }
        }
        _ => anyhow::bail!("unknown validation grid"),
    }
    Ok(text)
}

pub(in crate::compare) struct Row<'a> {
    pub data: &'a Value,
    pub recipe: &'a str,
    pub mean_loss: f64,
    pub mean_ap: f64,
    pub mean_accuracy: f64,
}

/// Input order breaks exact ties. Keep the deployment seed fixed at 42.
pub(in crate::compare) fn leaderboard<'a>(study: &'a Value, name: &str) -> Result<Vec<Row<'a>>> {
    let mut rows = vec![];
    for data in study["datasets"].as_array().context("missing grid")? {
        if data["dataset"] != name {
            continue;
        }
        let fits = data["fits"].as_array().context("missing fits")?;
        ensure!(fits.len() == SEEDS.len());
        let mean = |key: &str| -> Result<f64> {
            let mut sum = 0.;
            for fit in fits {
                sum += fit["TabRivet"]["scores"]["validation"][key]
                    .as_f64()
                    .context("missing score")?;
            }
            Ok(sum / fits.len() as f64)
        };
        rows.push(Row {
            data,
            recipe: data["recipe"].as_str().context("missing recipe")?,
            mean_loss: mean("log_loss")?,
            mean_ap: mean("average_precision")?,
            mean_accuracy: mean("accuracy")?,
        });
    }
    ensure!(rows.len() == 6);
    rows.sort_by(|a, b| a.mean_loss.total_cmp(&b.mean_loss));
    Ok(rows)
}

pub(super) fn print(study: &Value) -> Result<()> {
    for name in ["spam", "bank"] {
        let rows = leaderboard(study, name)?;
        println!(
            "\n{name} · validation means over {SEEDS:?} · selected {} · deploy seed {}",
            rows[0].recipe, SEEDS[0]
        );
        for row in rows {
            println!(
                "  {} · {} channels · log loss ↓ {:.6} · AP ↑ {:.6} · accuracy ↑ {:.2}%",
                row.recipe,
                row.data["features"],
                row.mean_loss,
                row.mean_ap,
                100. * row.mean_accuracy
            );
        }
    }
    Ok(())
}
