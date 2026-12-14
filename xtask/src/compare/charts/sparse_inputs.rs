//! Join the actual fitted nonzeros with the five requests that produced them.
use super::{Group, generated, panel};
use crate::compare::sparse_inputs::comparisons;
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn section_names() -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in csv::Reader::from_path("examples/msnbc/sections.csv")?.deserialize() {
        let (id, name): (usize, String) = entry?;
        ensure!(id == names.len());
        names.push(name);
    }
    ensure!(names.len() == 17);
    Ok(names)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (report, cases) = comparisons(dir, true)?;
    let names = section_names()?;
    // Vocabulary IDs start at 2 and follow lexical order ("10" before "2").
    let mut levels = (0..17).map(|i| i.to_string()).collect::<Vec<_>>();
    levels.sort();
    let mut csv = csv::Reader::from_path("examples/msnbc/validation.csv")?;
    let mut visitors = Vec::new();
    for (row, cells) in csv.deserialize::<[u8; 10]>().zip(report.examples) {
        let row = row?;
        for (i, &(column, value)) in cells.iter().enumerate() {
            if i < 4 {
                ensure!(column == i as u32, "unexpected count column");
            } else {
                let j = i - 4;
                let id = levels
                    .binary_search(&row[j].to_string())
                    .ok()
                    .context("unknown section")?;
                ensure!(
                    column as usize == 8 + 19 * j + 2 + id && value == 1.,
                    "unexpected lag column"
                );
            }
        }
        visitors.push(json!({"path": &row[..5], "counts": &row[5..9], "cells": cells}));
    }
    ensure!(visitors.len() == 10);
    generated(
        "design/sparse-visitors.json",
        &(json!({"names": names, "visitors": visitors}).to_string() + "\n"),
        write,
    )?;
    generated(
        "design/sparse-batches.json",
        &(serde_json::to_string(&cases)? + "\n"),
        write,
    )?;
    let mut times = String::from(
        "| Batch | Mode | Input bytes ↓ | Encode ms ↓ | Predict ms ↓ | Embed ms ↓ | Peak MiB ↓ |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut wall = String::from(
        "| Batch | Mode | Check ms | Wall ms ↓ | Wall − check ms ↓ |\n| ---: | --- | ---: | ---: | ---: |\n",
    );
    let (mut size, mut peak, mut predict, mut embed) = (vec![], vec![], vec![], vec![]);
    let labels = ["Dense", "CSR · 1", "CSR · 4"];
    for (c, title) in cases.iter().zip(["256 rows", "8,192 rows", "37,053 rows"]) {
        let mut ram = Group {
            title,
            bars: vec![],
        };
        for (i, label) in labels.into_iter().enumerate() {
            let mib = c.peak[i].context("missing sparse-input peak RAM")?;
            writeln!(
                times,
                "| {} | {label} | {} | {:.2} | {:.2} | {:.2} | {mib:.2} |",
                c.batch, c.max_input_bytes[i], c.transform_ms[i], c.predict_ms[i], c.embed_ms[i]
            )?;
            writeln!(
                wall,
                "| {} | {label} | {:.2} | {:.2} | {:.2} |",
                c.batch, c.check_ms[i], c.wall_ms[i], c.unchecked_wall_ms[i]
            )?;
            ram.bars.push((label, mib));
        }
        let group = |values: [f64; 3]| Group {
            title,
            bars: labels.into_iter().zip(values).collect(),
        };
        predict.push(group(c.predict_ms));
        embed.push(group(c.embed_ms));
        peak.push(ram);
        size.push(Group {
            title,
            bars: ["Dense", "CSR"]
                .into_iter()
                .zip(c.max_input_bytes.map(|b| b as f64 / 1_048_576.))
                .collect(),
        });
    }
    generated("design/sparse-times.md", &times, write)?;
    generated("design/sparse-wall.md", &wall, write)?;
    let per_pass = "All 37,053 visitors · median of six passes";
    Ok(vec![
        (
            "sparse-predict",
            panel("Prediction (ms)", per_pass, false, 2, &predict)?,
        ),
        (
            "sparse-embed",
            panel("Embedding (ms)", per_pass, false, 2, &embed)?,
        ),
        (
            "sparse-size",
            panel(
                "Input size (MiB)",
                "Largest batch · matrix buffers only",
                false,
                3,
                &size,
            )?,
        ),
        (
            "sparse-ram",
            panel(
                "Peak RAM (MiB)",
                "Whole process · median of six runs",
                false,
                2,
                &peak,
            )?,
        ),
    ])
}
