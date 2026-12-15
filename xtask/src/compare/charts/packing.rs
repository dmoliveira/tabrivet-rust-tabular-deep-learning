//! Fixed-order measurements and the separate experiment that changes order.
use super::{Group, generated, panel};
use crate::compare::packed_training;
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

// Use the actual training permutation, not a browser approximation.
#[path = "../../../../src/data/order.rs"]
mod order;

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (cases, grid) = packed_training::verify(data, true)?;
    let mut costs = String::from(
        "| Dataset | Reader | Shuffle bytes ↓ | Fit ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut paired = String::from(
        "| Dataset | Δ fit ms | Faster fits | Δ wall ms | Faster processes | Δ peak MiB |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut ram = vec![];
    let mut wall = vec![];
    for case in cases {
        let s = case.stats;
        let group = || Group {
            title: case.name,
            bars: vec![],
        };
        let (mut memory, mut time) = (group(), group());
        for (name, bytes, m) in [
            ("Dense", case.dense_bytes, s.previous),
            ("Packed", case.packed_bytes, s.current),
        ] {
            let peak = m.peak_mib.context("missing training RSS")?;
            memory.bars.push((name, peak));
            time.bars.push((name, m.wall_ms));
            writeln!(
                costs,
                "| {} | {name} | {bytes} | {:.2} | {:.2} | {peak:.2} |",
                case.name, m.operation_ms, m.wall_ms
            )?;
        }
        ram.push(memory);
        wall.push(time);
        writeln!(
            paired,
            "| {} | {:+.2} | {}/6 | {:+.2} | {}/6 | {:+.2} |",
            case.name,
            s.paired_ms,
            s.faster,
            s.paired_wall_ms,
            s.wall_faster,
            s.paired_peak_mib.context("missing paired RSS")?
        )?;
    }
    generated("design/packing-costs.md", &costs, write)?;
    generated("design/packing-pairs.md", &paired, write)?;

    let mut scores = String::from(
        "| Batches | Packed bytes | Seed 42 | Seed 7 | Seed 123 | Mean loss ↓ | SD |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut examples = vec![];
    let rows = 172_530;
    for trial in grid.trials {
        let mut seeds = vec![];
        write!(scores, "| {} | {} |", trial.blocks, trial.bytes)?;
        for fit in trial.fits {
            write!(scores, " {:.6} |", fit.loss)?;
            let mut batches = vec![];
            for batch in [1, 169, 337] {
                let preview =
                    order::BatchPreview::new(rows, 512, trial.blocks * 512, fit.seed, 1, batch)?;
                ensure!(preview.row_ids.len() == if batch == 337 { 498 } else { 512 });
                batches.push(preview);
            }
            seeds.push(
                json!({"seed":fit.seed, "loss":fit.loss, "epoch":fit.epoch, "batches":batches}),
            );
        }
        writeln!(scores, " {:.6} | {:.6} |", trial.mean, trial.stddev)?;
        examples.push(json!({"blocks":trial.blocks, "bytes":trial.bytes, "seeds":seeds}));
    }
    let viewer = json!({"rows":rows, "examples":examples});
    generated("design/packing.json", &(viewer.to_string() + "\n"), write)?;
    generated("design/packing-scores.md", &scores, write)?;
    let subtitle = "Training process · median of six · one thread";
    Ok(vec![
        (
            "packing-ram",
            panel("Peak RSS (MiB)", subtitle, false, 2, &ram)?,
        ),
        (
            "packing-wall",
            panel("Wall time (ms)", subtitle, false, 1, &wall)?,
        ),
    ])
}
