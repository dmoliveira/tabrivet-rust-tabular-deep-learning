//! Two uses of the same raw vectors: cosine search and network predictions.
use super::{Group, generated, panel, sparse_inputs::section_names};
use crate::compare::{digest, sparse_inputs::reuse::comparisons};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{fmt::Write, path::Path};

#[derive(Deserialize, Serialize)]
struct Reader {
    visitor: usize,
    neighbor: usize,
    cosine: f64,
    unit_cosine: f64,
    favorite: usize,
    probability: f64,
    unit_probability: f64,
    unit_favorite: usize,
    unit_best_probability: f64,
    #[serde(skip_serializing)]
    model_content_sha256: String,
    vector: Vec<f32>,
}

fn vectors(dir: &Path, model: &str, write: bool) -> Result<()> {
    let file = dir.join("embedding-vectors.csv");
    ensure!(
        digest(&file)? == "838b9ccf53406ac487041170062aa3acd49cc42bfc789871b0e00df6c6536154",
        "lesson 10 vectors differ from the verified export"
    );
    // Deserialize in column order: the final 32 float32 columns form one vector.
    let readers = csv::Reader::from_path(file)?
        .records()
        .map(|row| row?.deserialize(None))
        .collect::<csv::Result<Vec<Reader>>>()?;
    let names = section_names()?;
    ensure!(readers.len() == 10);
    for (i, r) in readers.iter().enumerate() {
        ensure!(
            r.visitor == i + 1
                && (1..=10).contains(&r.neighbor)
                && r.visitor != r.neighbor
                && (-1.0..=1.0).contains(&r.cosine)
                && (r.cosine - r.unit_cosine).abs() < 1e-6
                && r.favorite < names.len()
                && r.unit_favorite < names.len()
                && (0.0..=1.0).contains(&r.probability)
                && (0.0..=1.0).contains(&r.unit_best_probability)
                && (0.0..=r.unit_best_probability).contains(&r.unit_probability)
                && r.model_content_sha256 == model
                && r.vector.len() == 32
                && r.vector.iter().all(|x| x.is_finite())
                && r.vector.iter().any(|&x| x != 0.),
            "invalid embedding example {}",
            i + 1
        );
    }
    generated(
        "design/embedding-vectors.json",
        &(json!({ "names": names, "readers": readers }).to_string() + "\n"),
        write,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (report, cases) = comparisons(dir, true)?;
    vectors(dir, &report.model_content_sha256, write)?;
    generated(
        "design/embedding-times.json",
        &(serde_json::to_string(&cases)? + "\n"),
        write,
    )?;
    let mut table = String::from(
        "| Input | Method | Embed ms ↓ | Predict ms ↓ | Both ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut time, mut memory) = (vec![], vec![]);
    for (case, title) in cases
        .iter()
        .zip(["Dense · 1 thread", "CSR · 1 thread", "CSR · 4 threads"])
    {
        let mut ram = Group {
            title,
            bars: vec![],
        };
        let labels = ["Separate", "Reuse"];
        for (i, label) in labels.into_iter().enumerate() {
            let peak = case.peak[i].context("missing embedding peak RAM")?;
            writeln!(
                table,
                "| {title} | {label} | {:.2} | {:.2} | {:.2} | {:.2} | {peak:.2} |",
                case.embed_ms[i], case.predict_ms[i], case.combined_ms[i], case.wall_ms[i]
            )?;
            ram.bars.push((label, peak));
        }
        time.push(Group {
            title,
            bars: labels.into_iter().zip(case.combined_ms).collect(),
        });
        memory.push(ram);
    }
    generated("design/embedding-times.md", &table, write)?;
    Ok(vec![
        (
            "embedding-time",
            panel(
                "Embed + predict (ms)",
                "37,053 visitors · batches up to 8,192",
                false,
                2,
                &time,
            )?,
        ),
        (
            "embedding-ram",
            panel(
                "Peak RAM (MiB)",
                "Whole worker · median of six runs",
                false,
                2,
                &memory,
            )?,
        ),
    ])
}
