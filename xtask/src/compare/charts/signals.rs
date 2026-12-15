//! The same prediction records feed the paired scores, examples and error slices.
use super::{Group, energy, generated, motion, number, scaled_panel};
use crate::compare::paired::{SIGNALS, Suite, Trace, verify};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fmt::Write, path::Path};

pub(super) struct Predictions {
    /// Seed 42 (the lesson), 7 and 123, in the order verified by the supervisor.
    pub networks: [Trace; 3],
    /// The three tree fits have identical predictions, not just equal scores.
    pub trees: Trace,
}

pub(super) fn paired(data: &Value, write: bool) -> Result<Vec<(&'static str, String)>> {
    let name = data["dataset"].as_str().context("missing dataset")?;
    let fits = data["fits"].as_array().context("missing fits")?;
    let (left, right, key, other, digits) = match name {
        "energy" => ("RMSE ↓", "MAE ↓", "rmse", "mae", 3),
        "motion" => ("Log loss ↓", "Accuracy ↑", "log_loss", "accuracy", 5),
        "spam" | "bank" => ("Log loss ↓", "AP ↑", "log_loss", "average_precision", 5),
        _ => anyhow::bail!("unknown paired study"),
    };
    let mut table = format!(
        "| Model · seed | Val. {left} | Test {left} | Val. {right} | Test {right} |\n| --- | ---: | ---: | ---: | ---: |\n"
    );
    let mut costs = String::from(
        "| Model · seed | Epoch or round | Wall s ↓ | Peak MiB ↓ | Model KiB ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    for fit in fits {
        for (method, step, timer) in [
            ("TabRivet", "epoch", "train_wall_seconds"),
            ("XGBoost", "rounds", "fit_and_export_wall_seconds"),
        ] {
            let m = &fit[method];
            let label = format!("{method} · {}", fit["seed"]);
            writeln!(
                costs,
                "| {label} | {} | {:.3} | {:.2} | {:.2} |",
                m[step],
                number(&m[timer])?,
                number(&m["fit_peak_rss_bytes"])? / 1_048_576.,
                number(&m["model_bytes"])? / 1024.
            )?;
            if method == "XGBoost" && fit["seed"] != 42 {
                ensure!(fits[0][method]["scores"] == m["scores"]);
                continue;
            }
            let label = if method == "XGBoost" {
                "XGBoost · all"
            } else {
                &label
            };
            write!(table, "| {label} |")?;
            for field in [key, other] {
                for split in ["validation", "test"] {
                    let value = number(&m["scores"][split][field])?;
                    if field == "accuracy" {
                        write!(table, " {:.2}% |", value * 100.)?;
                    } else {
                        write!(table, " {value:.digits$} |")?;
                    }
                }
            }
            writeln!(table)?;
        }
    }
    generated(&format!("design/{name}-paired.md"), &table, write)?;
    generated(&format!("design/{name}-costs.md"), &costs, write)?;

    let chart = |title, field: &str| -> Result<String> {
        let percent = field == "accuracy";
        let mut groups = Vec::new();
        for (split, label) in [("validation", "Validation"), ("test", "Test")] {
            let mut bars = vec![];
            for (fit, model, short) in [
                (&fits[0], "TabRivet", "Seed 42"),
                (&fits[1], "TabRivet", "Seed 7"),
                (&fits[2], "TabRivet", "Seed 123"),
                (&fits[0], "XGBoost", "XGBoost"),
            ] {
                let value = number(&fit[model]["scores"][split][field])?;
                bars.push((short, if percent { 100. * value } else { value }));
            }
            groups.push(Group { title: label, bars });
        }
        scaled_panel(
            title,
            "Three networks · trees tied across seeds",
            percent || field == "average_precision",
            if percent { 2 } else { digits },
            &groups,
            match field {
                "accuracy" => 100.,
                "average_precision" => 1.,
                _ => 0.,
            },
        )
    };
    Ok(match name {
        "energy" => vec![
            ("energy-rmse", chart("RMSE (Wh)", key)?),
            ("energy-mae", chart("MAE (Wh)", other)?),
        ],
        "motion" => vec![
            ("motion-loss", chart("Log loss", key)?),
            ("motion-accuracy", chart("Accuracy (%)", other)?),
        ],
        "spam" => vec![
            ("spam-loss", chart("Log loss", key)?),
            ("spam-ap", chart("Average precision", other)?),
        ],
        "bank" => vec![
            ("bank-loss", chart("Log loss", key)?),
            ("bank-ap", chart("Average precision", other)?),
        ],
        _ => unreachable!(),
    })
}

/// Only merge tree rows after comparing the complete probability streams.
pub(super) fn load(dir: &Path, suite: Suite) -> Result<(Value, Vec<Predictions>)> {
    let mut records = Vec::new();
    let study = verify(dir, suite, |trace| {
        records.push(trace);
        Ok(())
    })?;
    let mut records = records.into_iter();
    let mut results = vec![];
    for (i, &(dataset, _, _)) in suite.cases.iter().enumerate() {
        let data = &study["datasets"][i];
        ensure!(data["dataset"] == dataset && study["include_test"] == true);
        let mut next = || {
            records
                .next()
                .context("expected three pairs of predictions")
        };
        let (first, trees, second, again, third, last) =
            (next()?, next()?, next()?, next()?, next()?, next()?);
        ensure!(
            trees.method == "XGBoost"
                && trees.predictions == again.predictions
                && trees.predictions == last.predictions,
            "tree predictions differ across seeds"
        );
        results.push(Predictions {
            networks: [first, second, third],
            trees,
        });
    }
    ensure!(records.next().is_none());
    Ok((study, results))
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (study, records) = load(dir, SIGNALS)?;
    let mut figures = vec![];
    for (i, predictions) in records.iter().enumerate() {
        let data = &study["datasets"][i];
        figures.extend(paired(data, write)?);
        if data["dataset"] == "energy" {
            figures.extend(energy::figures(dir, data, predictions, write)?);
        } else {
            figures.extend(motion::figures(dir, data, predictions, write)?);
        }
    }
    Ok(figures)
}
