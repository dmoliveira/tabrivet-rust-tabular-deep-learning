//! Per-window and per-person summaries from the same verified out-of-fold forecasts.
use super::{Group, generated, grouped, scaled_panel};
use crate::compare::{
    paired::folds::{self, POLICIES, Score, Study},
    report::median,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const METHODS: [&str; 2] = ["TabRivet", "XGBoost"];
const LABELS: [&str; 2] = ["Shuffled rows", "Whole people"];

fn peak(values: impl Iterator<Item = Option<u64>>) -> Result<f64> {
    let mut sizes = values
        .collect::<Option<Vec<_>>>()
        .context("missing peak RSS")?;
    ensure!(!sizes.is_empty() && sizes.len() % 2 == 1);
    sizes.sort_unstable();
    Ok(sizes[sizes.len() / 2] as f64 / 1_048_576.)
}

fn partitions(study: &Study, write: bool) -> Result<()> {
    let mut sizes = String::from(
        "| Group | Fold | Training rows | Held rows | Held IDs | Shared if shuffled | Shared if grouped |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Group | Rows | IDs | Largest group | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (check, label) in study.checks.iter().zip(["Car query", "Diner", "Person"]) {
        let preview = &check.audit.preview;
        let rows = preview["input"]["rows"].as_u64().context("missing rows")?;
        let mut seconds = check
            .splits
            .iter()
            .map(|t| t.wall_seconds)
            .collect::<Vec<_>>();
        writeln!(
            costs,
            "| {label} | {} | {} | {} | {:.2} | {:.2} |",
            grouped(rows),
            preview["input"]["groups"],
            preview["largest_group"],
            1000. * median(&mut seconds),
            peak(check.splits.iter().map(|t| t.peak_rss_bytes))?
        )?;
        for (i, fold) in check.audit.folds.iter().enumerate() {
            let g = &fold.grouped;
            writeln!(
                sizes,
                "| {label} | {i} | {} | {} | {} | {} | {} |",
                grouped(g.train_rows as u64),
                grouped(g.held_rows as u64),
                g.held_ids,
                fold.shuffled.shared_ids,
                g.shared_ids
            )?;
        }
    }
    generated("design/folds-counts.md", &sizes, write)?;
    generated("design/folds-splits.md", &costs, write)
}

// Only round when writing the offline browser data so last-bit differences
// in the platform logarithm cannot change the rendered page.
fn metrics(s: &Score) -> [f64; 3] {
    [s.log_loss, s.accuracy, s.macro_f1].map(|v| (v * 1e9).round() / 1e9)
}

fn people(study: &Study, write: bool) -> Result<()> {
    let mut table = String::from(
        "| Person | Windows | Fold | TabRivet rows ↓ | People ↓ | Δ loss | XGBoost rows ↓ | People ↓ | Δ loss |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer = Vec::new();
    for (&person, counts) in &study.locations {
        let rows = counts[0].iter().sum::<usize>();
        let fold = counts[1]
            .iter()
            .position(|&n| n == rows)
            .context("missing grouped fold")?;
        ensure!(counts[1].iter().sum::<usize>() == rows && counts[0].iter().all(|&n| n > 0));
        write!(table, "| {person} | {rows} | {fold} |")?;
        let mut scores = json!({});
        for method in METHODS {
            let mut losses = [0.; 2];
            for (i, policy) in POLICIES.into_iter().enumerate() {
                let fits = study.outcomes(policy, method)?;
                ensure!(fits.iter().all(|r| r.people[&person].0 == rows));
                let values = fits.map(|r| &r.people[&person].1);
                let average = Score::mean(values);
                losses[i] = average.log_loss;
                let mut seeds = Value::Object(Default::default());
                seeds["mean"] = json!(metrics(&average));
                for (fit, s) in fits.into_iter().zip(values) {
                    seeds[fit.seed.to_string()] = json!(metrics(s));
                }
                scores[method][policy] = seeds;
            }
            let [a, b] = losses;
            write!(table, " {a:.5} | {b:.5} | {:+.5} |", b - a)?;
        }
        writeln!(table)?;
        viewer.push(json!({"person":person,"counts":counts,"scores":scores}));
    }
    generated("design/folds-people.md", &table, write)?;
    generated(
        "design/folds-view.json",
        &format!("{}\n", serde_json::to_string(&viewer)?),
        write,
    )
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = folds::verified(data)?;
    partitions(&study, write)?;
    people(&study, write)?;
    let mut summary = String::from(
        "| Split | Model | Log loss ↓ | Accuracy ↑ | Macro F1 ↑ | Loss per person ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs =
        String::from("| Split | Model | Wall s ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: |\n");
    let mut seeds = String::from(
        "| Split | Model | Seed | Log loss ↓ | Accuracy ↑ | Macro F1 ↑ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut loss = Vec::new();
    let mut accuracy = Vec::new();
    for (policy, title) in POLICIES.into_iter().zip(LABELS) {
        let mut losses = Vec::new();
        let mut accuracies = Vec::new();
        for method in METHODS {
            let fits = study.outcomes(policy, method)?;
            let avg = Score::mean(fits.map(|r| &r.score));
            losses.push((method, avg.log_loss));
            accuracies.push((method, 100. * avg.accuracy));
            let person = fits.iter().map(|r| r.loss_per_person()).sum::<f64>() / 3.;
            writeln!(
                summary,
                "| {title} | {method} | {:.5} | {:.2}% | {:.4} | {person:.5} |",
                avg.log_loss,
                100. * avg.accuracy,
                avg.macro_f1
            )?;
            for r in fits {
                writeln!(
                    seeds,
                    "| {title} | {method} | {} | {:.5} | {:.2}% | {:.4} |",
                    r.seed,
                    r.score.log_loss,
                    100. * r.score.accuracy,
                    r.score.macro_f1
                )?;
            }
            let mut seconds = fits
                .iter()
                .flat_map(|r| r.seconds.iter().copied())
                .collect::<Vec<_>>();
            let ram = peak(fits.iter().flat_map(|r| r.peaks.iter().copied()))?;
            writeln!(
                costs,
                "| {title} | {method} | {:.3} | {ram:.2} |",
                median(&mut seconds)
            )?;
        }
        loss.push(Group {
            title,
            bars: losses,
        });
        accuracy.push(Group {
            title,
            bars: accuracies,
        });
    }
    generated("design/folds-scores.md", &summary, write)?;
    generated("design/folds-seeds.md", &seeds, write)?;
    generated("design/folds-fits.md", &costs, write)?;
    let subtitle = "5,962 windows · mean over three seeds";
    Ok(vec![
        (
            "folds-loss",
            scaled_panel("Log loss", subtitle, false, 5, &loss, 0.)?,
        ),
        (
            "folds-accuracy",
            scaled_panel("Accuracy (%)", subtitle, true, 2, &accuracy, 100.)?,
        ),
    ])
}
