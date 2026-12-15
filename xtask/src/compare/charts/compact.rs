//! Build the precision comparison and the rank swap from the same checked trace.
use super::{Group, generated, panel, scaled_panel};
use crate::compare::neighbor_votes::compact::{NAMES, verify};
use anyhow::{Context, Result, ensure};
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = verify(data, true)?;
    let example = report.example.context("missing changed letter")?;
    let a = &example["modes"][0]["hits"];
    let b = &example["modes"][1]["hits"];
    ensure!(
        example["row"] == 1169
            && example["truth"] == "E"
            && a[2]["label"] == "E"
            && b[2]["label"] == "S"
            && [0, 1, 3, 2]
                .into_iter()
                .enumerate()
                .all(|(i, j)| a[i]["row"] == b[j]["row"]),
        "expected a swap at the voting boundary"
    );
    generated(
        "design/compact-index.json",
        &(example.to_string() + "\n"),
        write,
    )?;

    let mut memory = vec![];
    let mut ram = vec![];
    let mut search = vec![];
    let mut predict = vec![];
    let mut missing = vec![];
    let mut precision = vec![];
    let mut timing = String::from(
        "| Data | Format | Search@10 ms ↓ | Build ms ↓ | Predict ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut quality = String::from(
        "| Data | Format | Precision@10 ↑ | Accuracy ↑ | Brier ↓ | Log loss ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut changes = String::from(
        "| Data | Seed | Same first ID ↑ | Shared top 10 ↑ | Votes changed | Answers changed | Correct ↑ F32 → Int8 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut details = String::from(
        "| Data | Seed | Epoch | Fit s ↓ | Peak MiB ↓ | Log loss ↓ F32 → Int8 | Brier ↓ F32 → Int8 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (case, title) in report.cases.iter().zip(["Letters", "Digits"]) {
        let (votes, scan) = case.summary()?;
        let n = case.queries;
        let group = || Group {
            title,
            bars: vec![],
        };
        let (mut bytes, mut peak, mut top, mut csv) = (group(), group(), group(), group());
        let (mut lost, mut relevant) = (group(), group());
        for (k, label) in [(1, "Top 1"), (3, "Top 3"), (10, "Top 10")] {
            let slots = n * k * case.fits.len();
            let mut shared = 0;
            let mut same = 0;
            for fit in &case.fits {
                shared += fit.quality.overlap[k - 1];
                same += fit.quality.retrieval[1].same_label[k - 1];
            }
            lost.bars
                .push((label, 100. * (slots - shared) as f64 / slots as f64));
            relevant
                .bars
                .push((label, 100. * same as f64 / slots as f64));
        }
        missing.push(lost);
        precision.push(relevant);
        for fit in &case.fits {
            let q = &fit.quality;
            let [a, b] = &q.blended;
            writeln!(
                changes,
                "| {title} | {} | {}/{n} | {}/{} | {} | {} | {} → {} |",
                fit.seed,
                q.overlap[0],
                q.overlap[9],
                n * 10,
                q.changed_votes,
                q.changed_classes.len(),
                a.correct,
                b.correct
            )?;
            let t = &fit.training;
            writeln!(
                details,
                "| {title} | {} | {} | {:.3} | {:.2} | {:.6} → {:.6} | {:.6} → {:.6} |",
                fit.seed,
                t.epoch,
                t.wall_seconds,
                t.peak_bytes.context("missing fit peak")? as f64 / 1_048_576.,
                a.log_loss,
                b.log_loss,
                a.brier,
                b.brier
            )?;
        }
        for (m, name) in NAMES.into_iter().enumerate() {
            let s = &votes[m];
            let mib = s.peak_mib.context("missing peak memory")?;
            writeln!(
                timing,
                "| {title} | {name} | {:.2} | {:.2} | {:.2} | {:.2} | {mib:.2} |",
                scan.ms[m], s.index_ms, s.predict_ms, s.wall_ms
            )?;
            bytes
                .bars
                .push((name, case.index_bytes[m] as f64 / 1_048_576.));
            peak.bars.push((name, mib));
            top.bars.push((name, scan.ms[m]));
            csv.bars.push((name, s.predict_ms));
            let mut same = 0;
            let mut correct = 0;
            let mut loss = 0.;
            let mut brier = 0.;
            for fit in &case.fits {
                let q = &fit.quality;
                same += q.retrieval[m].same_label[9];
                correct += q.blended[m].correct;
                loss += q.blended[m].log_loss;
                brier += q.blended[m].brier;
            }
            let seeds = case.fits.len() as f64;
            let count = n as f64 * seeds;
            writeln!(
                quality,
                "| {title} | {name} | {:.3}% | {:.3}% | {:.6} | {:.6} |",
                100. * same as f64 / (10. * count),
                100. * correct as f64 / count,
                brier / seeds,
                loss / seeds
            )?;
        }
        memory.push(bytes);
        ram.push(peak);
        search.push(top);
        predict.push(csv);
    }
    generated("design/compact-quality.md", &quality, write)?;
    generated("design/compact-changes.md", &changes, write)?;
    generated("design/compact-details.md", &details, write)?;
    generated("design/compact-time.md", &timing, write)?;
    let speed = "Seed 42 · four threads · six-run median";
    Ok(vec![
        (
            "compact-missing",
            panel(
                "Missing IDs (%)",
                "Float32 matches outside the Int8 list",
                false,
                2,
                &missing,
            )?,
        ),
        (
            "compact-precision",
            scaled_panel(
                "Same label (%)",
                "Int8 matches with the true label",
                true,
                2,
                &precision,
                100.,
            )?,
        ),
        (
            "compact-size",
            panel(
                "Index size (MiB)",
                "Coordinates, lengths and training labels",
                false,
                2,
                &memory,
            )?,
        ),
        (
            "compact-ram",
            panel(
                "Peak RAM (MiB)",
                "CSV voting · median per process",
                false,
                2,
                &ram,
            )?,
        ),
        (
            "compact-search",
            panel("Top 10 search (ms)", speed, false, 2, &search)?,
        ),
        (
            "compact-predict",
            panel("CSV voting (ms)", speed, false, 2, &predict)?,
        ),
    ])
}
