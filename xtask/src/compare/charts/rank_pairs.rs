//! Show exactly which rows form each restaurant preference, plus both
//! independent native timing sessions. No models are fitted to render a page.
use super::{Group, generated, grouped, order, panel};
use crate::compare::rank_pairs::{Summary, archived};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

fn restaurants(case: &Summary, write: bool) -> Result<()> {
    let mut csv = csv::Reader::from_path("examples/restaurants/train.csv")?;
    let columns: Vec<_> = csv.headers()?.iter().skip(3).map(str::to_owned).collect();
    let rows = csv.into_records().collect::<csv::Result<Vec<_>>>()?;
    ensure!(rows.len() as u64 == case.rows && case.sampled == 0);
    let mut diners = vec![];
    let mut starts = vec![];
    let (mut first, mut total, mut identical, mut affected) = (0, 0, 0, 0);
    for ratings in rows.chunk_by(|a, b| a[0] == b[0]) {
        let group = &ratings[0][0];
        let venues: Vec<_> = ratings.iter().map(|r| &r[1]).collect();
        let grades = ratings
            .iter()
            .map(|r| r[2].parse())
            .collect::<Result<Vec<u8>, _>>()?;
        ensure!(
            group.bytes().all(|c| c.is_ascii_alphanumeric())
                && venues.iter().all(|s| s.bytes().all(|c| c.is_ascii_digit()))
                && grades.iter().all(|&g| g <= 2)
                && ratings.len() as u64 <= case.longest
        );
        // Tiny lists allow a transparent reference implementation: stable
        // grade order, higher row first, omit all equal-grade combinations.
        let mut ids: Vec<_> = (0..ratings.len()).collect();
        ids.sort_by_key(|&i| grades[i]);
        let mut pairs = vec![];
        // These eight categorical columns use min_frequency = 1. Check raw
        // differences against the fitted preview in `cargo notebooks ranking --check`.
        let features: Vec<Vec<_>> = ratings.iter().map(|r| r.iter().skip(3).collect()).collect();
        let mut input_differences = vec![];
        for &hi in &ids {
            for &lo in &ids {
                if grades[hi] > grades[lo] {
                    pairs.push([first + hi, first + lo]);
                    input_differences.push(
                        features[hi]
                            .iter()
                            .zip(&features[lo])
                            .filter(|(a, b)| a != b)
                            .count(),
                    );
                }
            }
        }
        ensure!(!pairs.is_empty() && pairs.len() <= 4096);
        total += pairs.len();
        identical += input_differences.iter().filter(|&&d| d == 0).count();
        affected += usize::from(input_differences.contains(&0));
        starts.push(first);
        diners.push(json!({"group": group, "first_row": first, "venues": venues,
            "grades": grades, "pairs": pairs, "features": features, "input_differences": input_differences}));
        first += ratings.len();
    }
    ensure!(diners.len() as u64 == case.queries && total as u64 == case.used);
    let mut epochs = vec![];
    for epoch in 0..u32::try_from(case.epochs)? {
        let mut schedule: Vec<_> = (0..diners.len()).collect();
        for block in schedule.chunks_mut(case.shuffle_batches) {
            order::permute(block, 42, epoch, starts[block[0]] as u64);
        }
        epochs.push(schedule);
    }
    let viewer = json!({"diners": diners, "epochs": epochs, "columns": columns});
    let text = viewer.to_string();
    ensure!(!text.contains("--") && !text.contains(['<', '>']) && columns.len() == 8);
    generated(
        "design/rank-pairs-matches.md",
        &format!(
            "Across **{affected} of {} diners**, **{} of {}** training comparisons have identical model inputs but different ratings.\n",
            diners.len(),
            grouped(identical as u64),
            grouped(total as u64)
        ),
        write,
    )?;
    generated("design/rank-pairs.json", &(text + "\n"), write)
}

fn costs(cases: &[Summary], path: &str, write: bool) -> Result<()> {
    let mut table = String::from(
        "| Dataset | Fit ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut paired = String::from(
        "| Dataset | Δ fit ms | Faster fits | Δ wall ms | Faster processes | Δ peak MiB |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for case in cases {
        let s = &case.stats;
        let (a, b) = (&s.previous, &s.current);
        writeln!(
            table,
            "| {} | {:.2} → {:.2} | {:.2} → {:.2} | {:.2} → {:.2} |",
            case.name,
            a.operation_ms,
            b.operation_ms,
            a.wall_ms,
            b.wall_ms,
            a.peak_mib.context("missing control peak")?,
            b.peak_mib.context("missing candidate peak")?
        )?;
        writeln!(
            paired,
            "| {} | {:+.2} | {}/6 | {:+.2} | {}/6 | {:+.2} |",
            case.name,
            s.paired_ms,
            s.faster,
            s.paired_wall_ms,
            s.wall_faster,
            s.paired_peak_mib.context("missing paired peak")?
        )?;
    }
    generated(path, &format!("{table}\n{paired}"), write)
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let [order, full] = archived(data)?;
    restaurants(&full[1], write)?;
    costs(&order, "design/rank-order-costs.md", write)?;
    costs(&full, "design/rank-pairs-costs.md", write)?;
    let mut work = String::from(
        "| Dataset | Training rows | Queries | Longest list | Unequal pairs | Used per epoch | Epochs |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut scores = String::from(
        "| Dataset | Validation rows | Queries scored | Best epoch | NDCG@10 ↑ | MRR@10 ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut wall, mut ram) = (vec![], vec![]);
    for c in &full {
        writeln!(
            work,
            "| {} | {} | {} | {} | {} | {} | {} |",
            c.name,
            grouped(c.rows),
            grouped(c.queries),
            grouped(c.longest),
            grouped(c.available),
            grouped(c.used),
            c.epochs
        )?;
        writeln!(
            scores,
            "| {} | {} | {} / {} | {} | {:.4} | {:.4} |",
            c.name,
            grouped(c.validation_rows),
            grouped(c.validation_queries - c.skipped),
            grouped(c.validation_queries),
            c.best_epoch,
            c.ndcg,
            c.mrr
        )?;
        let (a, b) = (&c.stats.previous, &c.stats.current);
        let bars = |x, y| Group {
            title: c.name,
            bars: vec![("Before", x), ("After", y)],
        };
        wall.push(bars(a.wall_ms, b.wall_ms));
        ram.push(bars(
            a.peak_mib.context("missing peak")?,
            b.peak_mib.context("missing peak")?,
        ));
    }
    generated("design/rank-pairs-work.md", &work, write)?;
    generated("design/rank-pairs-scores.md", &scores, write)?;
    let subtitle = "RankNet · six processes per version";
    Ok(vec![
        (
            "rank-pairs-wall",
            panel("Wall time (ms)", subtitle, false, 1, &wall)?,
        ),
        (
            "rank-pairs-ram",
            panel("Peak RSS (MiB)", subtitle, false, 2, &ram)?,
        ),
    ])
}
