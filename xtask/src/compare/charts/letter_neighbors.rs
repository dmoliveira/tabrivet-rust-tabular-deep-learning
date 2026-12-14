//! Examples from the lesson and full-validation quality and time measurements.
use super::{Group, generated, panel, scaled_panel};
use crate::compare::{
    digest,
    letter_neighbors::{QUERIES, comparisons},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{fmt::Write, path::Path};

#[derive(Deserialize)]
struct Match {
    validation_row: usize,
    actual: u8,
    network: u8,
    space: String,
    rank: usize,
    training_row: usize,
    label: u8,
    cosine: f64,
    model_content_sha256: String,
}

fn examples(dir: &Path, model: &str, write: bool) -> Result<()> {
    let file = dir.join("letter-examples.csv");
    ensure!(
        digest(&file)? == "8c280bd80daf0e8cd27c7b219d0bfe4ab2dd4fdf7ad59b34dab4828b5b9ff919",
        "lesson 19 examples differ from the verified export"
    );
    let rows = csv::Reader::from_path(file)?
        .deserialize::<Match>()
        .collect::<csv::Result<Vec<_>>>()?;
    ensure!(rows.len() == 12 * 20);
    let mut examples = vec![];
    for group in rows.as_chunks::<20>().0 {
        let first = &group[0];
        let list = |space, items: &[Match]| -> Result<Vec<_>> {
            let mut hits = vec![];
            for (i, h) in items.iter().enumerate() {
                ensure!(
                    h.model_content_sha256 == model
                        && h.validation_row == first.validation_row
                        && h.actual == first.actual
                        && h.network == first.network
                        && h.label < 26
                        && h.actual < 26
                        && h.network < 26
                        && h.space == space
                        && h.rank == i + 1
                        && (1..=12_136).contains(&h.training_row)
                        && (-1.0..=1.0).contains(&h.cosine),
                    "invalid example for validation row {}",
                    h.validation_row
                );
                hits.push((h.training_row, h.label, h.cosine));
            }
            Ok(hits)
        };
        examples.push(json!({
            "row": first.validation_row, "actual": first.actual, "network": first.network,
            "inputs": list("inputs", &group[..10])?,
            "embeddings": list("embeddings", &group[10..])?,
        }));
    }
    generated(
        "design/letter-neighbors.json",
        &(serde_json::to_string(&examples)? + "\n"),
        write,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (fits, comparisons) = comparisons(dir, true)?;
    examples(dir, &fits[0].inputs.model_content_sha256, write)?;
    let inputs = fits[0].inputs.same_label_hits;
    let mut seeds = Vec::new();
    let mut accuracy = Vec::new();
    let percent = |n: usize, k: usize| n as f64 / (k * QUERIES) as f64 * 100.;
    let mut correct = String::from(
        "| Seed | Epoch | Inputs ↑ | Learned ↑ | Network ↑ | Both learned and network |\n| ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (fit, title) in fits.iter().zip(["Seed 42", "Seed 7", "Seed 123"]) {
        let hits = fit.embeddings.same_label_hits;
        let network = fit.embeddings.network_hits.context("network count")?;
        let both = fit.embeddings.both_correct.context("joint count")?;
        seeds.push(json!({"seed":fit.seed, "hits":hits, "network":network, "both":both}));
        writeln!(
            correct,
            "| {} | {} | {} | {} | {network} | {both} |",
            fit.seed, fit.epoch, inputs[0], hits[0]
        )?;
        accuracy.push(Group {
            title,
            bars: vec![
                ("Inputs", percent(inputs[0], 1)),
                ("Learned", percent(hits[0], 1)),
                ("Network", percent(network, 1)),
            ],
        });
    }
    generated("design/letter-correct.md", &correct, write)?;
    generated(
        "design/letter-precision.json",
        &(json!({"queries":QUERIES,"inputs":inputs,"seeds":seeds}).to_string() + "\n"),
        write,
    )?;
    let precision =
        [(1, "Closest match"), (5, "First five"), (10, "First ten")].map(|(k, title)| Group {
            title,
            bars: vec![
                ("Inputs", percent(inputs[k - 1], k)),
                (
                    "Learned",
                    percent(fits[0].embeddings.same_label_hits[k - 1], k),
                ),
            ],
        });
    let mut table = String::from(
        "| k | Inputs | Learned · 42 | Learned · 7 | Learned · 123 |\n| ---: | ---: | ---: | ---: | ---: |\n",
    );
    for k in 1..=10 {
        write!(table, "| {k} | {:.2}% |", percent(inputs[k - 1], k))?;
        for fit in &fits {
            write!(
                table,
                " {:.2}% |",
                percent(fit.embeddings.same_label_hits[k - 1], k)
            )?;
        }
        table.push('\n');
    }
    generated("design/letter-precision.md", &table, write)?;
    let (mut time, mut ram) = (Vec::new(), Vec::new());
    let header = "| Space | Method | Prepare ms ↓ | Index ms ↓ | Search ms ↓ | Check ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    let (mut search, mut preparation) = (header.to_owned(), header.to_owned());
    for (case, space) in comparisons.iter().zip(["Inputs", "Learned"]) {
        let mut speed = Group {
            title: space,
            bars: vec![],
        };
        let mut memory = Group {
            title: space,
            bars: vec![],
        };
        for (samples, table, group, labels, is_ram) in [
            (
                &case.search,
                &mut search,
                &mut speed,
                &["Single", "Batch · 1", "Batch · 4"][..],
                false,
            ),
            (
                &case.preparation,
                &mut preparation,
                &mut memory,
                &["All rows", "512 rows"][..],
                true,
            ),
        ] {
            for (t, &label) in samples.iter().zip(labels) {
                let peak = t.peak.context("missing letter search peak RAM")?;
                writeln!(
                    table,
                    "| {space} | {label} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {peak:.2} |",
                    t.prepare_ms, t.index_ms, t.search_ms, t.check_ms, t.wall_ms
                )?;
                group
                    .bars
                    .push((label, if is_ram { peak } else { t.search_ms }));
            }
        }
        time.push(speed);
        ram.push(memory);
    }
    generated("design/letter-search.md", &search, write)?;
    generated("design/letter-preparation.md", &preparation, write)?;
    Ok(vec![
        (
            "letter-precision",
            scaled_panel(
                "Precision (%)",
                "Same letter in the first k slots · seed 42",
                true,
                2,
                &precision,
                100.,
            )?,
        ),
        (
            "letter-accuracy",
            scaled_panel(
                "Accuracy (%)",
                "One answer per validation letter",
                true,
                2,
                &accuracy,
                100.,
            )?,
        ),
        (
            "letter-search",
            panel(
                "Search time (ms)",
                "1,891 queries · 10 matches each",
                false,
                2,
                &time,
            )?,
        ),
        (
            "letter-ram",
            panel(
                "Peak RAM (MiB)",
                "Vary encoding batch · 4 search threads",
                false,
                2,
                &ram,
            )?,
        ),
    ])
}
