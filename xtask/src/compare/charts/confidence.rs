//! Plot only verified pairs. Preserve all three seeds so a small mean
//! improvement cannot hide a regression in an individual comparison.
use super::{Group, generated, panel};
use crate::compare::{
    confidence::{Report, Study, diagrams, lesson, peak},
    report::median,
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let [study, repeat] = Study::published(data)?;
    let letters = &study.datasets[1];
    let primary = &letters.models[0];
    ensure!(
        study.worker_sha256 == "eadd42306990d6957203a9cc32ef908000b5521292c32101fa021349f94e1e6d"
            && study.previous_sha256.as_deref()
                == Some("e86f3d7b534e0741a7de595fc4fadc81d74d24d21eda158fd5cd128f3bf21258")
            && primary.content_sha256
                == "bd56c016e585547bbbab8fe59ba259cbb1ebde0efe65a669131bd38461419050"
            && primary.original.hits[0] == 2885
            && primary.original.hits[2] == 2995,
        "unexpected classifier or confidence study"
    );
    let probabilities = primary.example.as_ref().context("missing test letter")?;
    let mut order: Vec<_> = (0..probabilities.len()).collect();
    order.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]));
    let row = csv::Reader::from_path("examples/letters/test.csv")?
        .into_records()
        .nth(11)
        .context("missing row 12")??;
    ensure!(
        row.get(0) == Some("20") && order[..3] == [13, 20, 3],
        "wrong letter illustration"
    );
    let example =
        json!({"probabilities": probabilities, "temperature": primary.calibration.temperature});
    generated("design/letter-example.json", &format!("{example}\n"), write)?;
    let bands = letters
        .models
        .iter()
        .map(|m| {
            json!({
                "seed":m.seed, "temperature":m.calibration.temperature,
                "original":m.original.confidence_bins, "scaled":m.scaled.confidence_bins
            })
        })
        .collect::<Vec<_>>();
    generated(
        "design/letter-bands.json",
        &format!("{}\n", serde_json::to_string(&bands)?),
        write,
    )?;

    let paired = |metric: fn(&Report) -> f64| {
        letters
            .models
            .iter()
            .zip(["Seed 42", "Seed 7", "Seed 123"])
            .map(|(m, title)| Group {
                title,
                bars: vec![
                    ("Before", metric(&m.original)),
                    ("Scaled", metric(&m.scaled)),
                ],
            })
            .collect::<Vec<_>>()
    };
    let scope = "3,010 test letters · same model in each pair";
    let mut figures = vec![
        (
            "confidence-loss",
            panel("Log loss", scope, false, 4, &paired(|r| r.log_loss))?,
        ),
        (
            "confidence-brier",
            panel("Brier score", scope, false, 4, &paired(|r| r.brier_score))?,
        ),
    ];
    let mut elapsed = Vec::new();
    let mut memory = Vec::new();
    for (fit, label) in std::iter::once(&primary.calibration)
        .chain(&letters.replays)
        .zip(["2,963", "94,816", "379,264"])
    {
        let ms = median(
            &mut fit
                .samples
                .iter()
                .map(|s| s.elapsed_seconds * 1000.)
                .collect::<Vec<_>>(),
        );
        let mib =
            peak(&fit.samples.iter().collect::<Vec<_>>()).context("missing temperature peak")?;
        elapsed.push((label, ms));
        memory.push((label, mib));
    }
    let scope = "Letters · 1× real, 32× and 128× replay";
    let title = "Rows in temperature fit · seed 42";
    figures.push((
        "confidence-fit",
        panel(
            "Fit time (ms)",
            scope,
            false,
            2,
            &[Group {
                title,
                bars: elapsed,
            }],
        )?,
    ));
    figures.push((
        "confidence-memory",
        panel(
            "Peak RAM (MiB)",
            scope,
            false,
            2,
            &[Group {
                title,
                bars: memory,
            }],
        )?,
    ));

    let mut latency = Vec::new();
    let mut ram = Vec::new();
    for (dataset, title) in study.datasets.iter().zip(["Banknote", "Letters"]) {
        let mut t99 = Group {
            title,
            bars: Vec::new(),
        };
        let mut rss = Group {
            title,
            bars: Vec::new(),
        };
        for t in dataset.timings() {
            if t.method != "previous" && t.batch == 1 {
                let label = version(t.method)?;
                t99.bars.push((label, t.p99));
                rss.bars
                    .push((label, t.peak_mib.context("missing inference peak")?));
            }
        }
        latency.push(t99);
        ram.push(rss);
    }
    generated("design/confidence-times.md", &table(&study)?, write)?;
    generated("design/confidence-repeat.md", &table(&repeat)?, write)?;
    generated(
        "design/reliability-times.md",
        &diagrams::published(data, &study)?,
        write,
    )?;
    let scope = "One row · medians of six fresh processes";
    figures.push((
        "confidence-p99",
        panel("p99 (µs)", scope, false, 3, &latency)?,
    ));
    figures.push((
        "confidence-ram",
        panel("Peak RAM (MiB)", scope, false, 2, &ram)?,
    ));
    let lessons = lesson::published(data, primary)?;
    generated("design/lesson-batches.md", &lessons.table, write)?;
    for (name, title, values) in [
        ("lesson-batches-time", "Lesson time (s)", lessons.seconds),
        ("lesson-batches-ram", "Peak RAM (MiB)", lessons.peaks),
    ] {
        let groups = [0, 1].map(|i| Group {
            title: ["Session 1", "Session 2"][i],
            bars: vec![("3,010 rows", values[i][0]), ("256 rows", values[i][1])],
        });
        figures.push((
            name,
            panel(
                title,
                "Confidence · median of six runs per version",
                false,
                2,
                &groups,
            )?,
        ));
    }
    Ok(figures)
}

fn version(method: &str) -> Result<&'static str> {
    Ok(match method {
        "previous" => "8e50259",
        "original" => "Before",
        "scaled" => "Scaled",
        _ => anyhow::bail!("unknown confidence method"),
    })
}

fn table(study: &Study) -> Result<String> {
    let mut table = String::from(
        "| Test CSV | Batch | Version | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Rows/s ↑ | Peak MiB ↓ | Wall s ↓ |\n| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (dataset, title) in study.datasets.iter().zip(["Banknote", "Letters"]) {
        for t in dataset.timings() {
            let label = version(t.method)?;
            let mib = t.peak_mib.context("missing inference peak")?;
            writeln!(
                table,
                "| {title} | {} | {label} | {:.3} | {:.3} | {:.3} | {:.0} | {mib:.2} | {:.3} |",
                t.batch, t.p50, t.p95, t.p99, t.rate, t.wall
            )?;
        }
    }
    Ok(table)
}
