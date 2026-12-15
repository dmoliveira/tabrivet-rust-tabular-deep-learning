//! The same prediction records feed the paired scores, examples and error slices.
use super::{Group, energy, generated, motion, number, scaled_panel};
use crate::compare::paired::{SIGNALS, Trace, verify};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fmt::Write, path::Path};

pub(super) struct Predictions {
    /// Seed 42 (the lesson), 7 and 123, in the order verified by the supervisor.
    pub networks: [Trace; 3],
    /// The three tree fits have identical predictions, not just equal scores.
    pub trees: Trace,
}

fn paired(data: &Value, write: bool) -> Result<Vec<(&'static str, String)>> {
    let name = data["dataset"].as_str().context("missing dataset")?;
    let fits = data["fits"].as_array().context("missing fits")?;
    let energy = name == "energy";
    let (left, right, key, other, digits) = if energy {
        ("RMSE ↓", "MAE ↓", "rmse", "mae", 3)
    } else {
        ("Log loss ↓", "Accuracy ↑", "log_loss", "accuracy", 5)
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
            percent,
            if percent { 2 } else { digits },
            &groups,
            if percent { 100. } else { 0. },
        )
    };
    Ok(if energy {
        vec![
            ("energy-rmse", chart("RMSE (Wh)", key)?),
            ("energy-mae", chart("MAE (Wh)", other)?),
        ]
    } else {
        vec![
            ("motion-loss", chart("Log loss", key)?),
            ("motion-accuracy", chart("Accuracy (%)", other)?),
        ]
    })
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut records = Vec::new();
    let study = verify(dir, SIGNALS, |trace| {
        records.push(trace);
        Ok(())
    })?;
    let mut records = records.into_iter();
    let mut figures = vec![];
    for (i, dataset) in ["energy", "motion"].into_iter().enumerate() {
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
        let predictions = Predictions {
            networks: [first, second, third],
            trees,
        };
        figures.extend(paired(data, write)?);
        if dataset == "energy" {
            figures.extend(energy::figures(dir, data, &predictions, write)?);
        } else {
            figures.extend(motion::figures(dir, data, &predictions, write)?);
        }
    }
    ensure!(records.next().is_none());
    Ok(figures)
}
