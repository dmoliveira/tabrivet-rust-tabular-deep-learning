//! Check the input identities and complete-pair counts before rendering.
use super::{Group, Replay, panel};
use crate::compare::report::median;
use crate::scan::{Trial, medians};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fmt::Write, fs::File, path::Path};

#[derive(Deserialize)]
struct Evidence {
    scans: [Scan; 2],
    repeat_1m: Scan,
}

#[derive(Deserialize, PartialEq)]
struct Input {
    rows: u32,
    sha256: String,
}

#[derive(Deserialize)]
struct Scan {
    train: Input,
    comparison: Input,
    correlations: [Pair; 6],
    trials: Vec<Trial>,
}

#[derive(Deserialize, PartialEq)]
struct Pair {
    left: String,
    right: String,
    pairs: u32,
    pearson: f64,
}

#[derive(Deserialize)]
struct CategoryTrial {
    pair: usize,
    method: String,
    elapsed_seconds: f64,
    wall_seconds: f64,
    peak_rss_bytes: u64,
    peak_at_exit_bytes: u64,
}

#[derive(Deserialize)]
struct CategoryScan {
    recipe: String,
    train: Input,
    comparison: Input,
    trials: Vec<CategoryTrial>,
}

pub(super) fn category_times(data: &Path, write: bool) -> Result<()> {
    #[derive(Deserialize)]
    struct Archive {
        runs: Vec<CategoryScan>,
    }
    let archive: Archive =
        serde_json::from_reader(File::open(data.join("native-category-shift.json"))?)?;
    let mut table = String::from(
        "| Measurement ↓ | Before | With TV | Paired change |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut found = false;
    for run in archive.runs {
        let repeated = run.recipe == "msnbc/next";
        let (pairs, rest) = run.trials.as_chunks::<2>();
        ensure!(
            rest.is_empty() && pairs.len() == if repeated { 10 } else { 1 },
            "missing category scan trials"
        );
        let mut samples = Vec::new();
        for (i, pair) in pairs.iter().enumerate() {
            let ordered = [&pair[i % 2], &pair[1 - i % 2]];
            for (t, method) in ordered.into_iter().zip(["base", "new"]) {
                ensure!(
                    t.method == method
                        && t.pair == i + 1
                        && t.elapsed_seconds > 0.
                        && t.wall_seconds >= t.elapsed_seconds
                        && t.peak_rss_bytes > 0
                        && t.peak_at_exit_bytes >= t.peak_rss_bytes,
                    "invalid category trial for {} pair {}",
                    run.recipe,
                    i + 1
                );
            }
            samples.push(ordered);
        }
        if repeated {
            ensure!(
                !found && (run.train.rows, run.comparison.rows) == (172_530, 37_053),
                "expected one MSNBC study on the original split"
            );
            found = true;
            let mut row = |name: &str, metric: fn(&CategoryTrial) -> f64| -> Result<()> {
                let mut base = Vec::new();
                let mut new = Vec::new();
                let mut delta = Vec::new();
                for [a, b] in &samples {
                    let (a, b) = (metric(a), metric(b));
                    base.push(a);
                    new.push(b);
                    delta.push(100. * (b / a - 1.));
                }
                writeln!(
                    table,
                    "| {name} | {:.2} | {:.2} | {:+.2}% |",
                    median(&mut base),
                    median(&mut new),
                    median(&mut delta)
                )?;
                Ok(())
            };
            row("Scan (ms)", |t| 1000. * t.elapsed_seconds)?;
            row("Whole process (ms)", |t| 1000. * t.wall_seconds)?;
            row("Peak RAM at exit (MiB)", |t| {
                t.peak_at_exit_bytes as f64 / 1_048_576.
            })?;
        }
    }
    ensure!(found, "missing MSNBC category scan");
    super::generated("design/category-times.md", &table, write)
}

pub(super) fn figures(data: &Path, runs: &[Replay]) -> Result<Vec<(&'static str, String)>> {
    let evidence: Evidence =
        serde_json::from_reader(File::open(data.join("native-describe.json"))?)?;
    let mut rates = Vec::new();
    let mut memory = Vec::new();
    let columns = ["a", "b", "h", "y"];
    let [first, large] = &evidence.scans;
    let repeat = &evidence.repeat_1m;
    ensure!(
        repeat.train == first.train
            && repeat.comparison == first.comparison
            && repeat.correlations == first.correlations,
        "the 1M repeat differs from the original scan"
    );
    for (scan, rows, observed_h, title) in [
        (
            first,
            1_000_000,
            895_370,
            "1M training rows · first session",
        ),
        (
            large,
            100_000_000,
            89_548_208,
            "100M training rows · first session",
        ),
        (
            repeat,
            1_000_000,
            895_370,
            "1M training rows · later repeat",
        ),
    ] {
        ensure!(
            scan.train.rows == rows
                && runs.iter().any(|r| r.rows == rows
                    && r.threads == 4
                    && r.train_sha256 == scan.train.sha256)
                && scan.comparison.rows == 8192
                && scan.comparison.sha256
                    == "e53a471fb09ad83a551c8d0797bb04f416b07a398f171b917dece548deb7af2c",
            "scan does not match the {rows}-row replay"
        );
        for (j, &right) in columns.iter().enumerate() {
            for &left in &columns[..j] {
                let p = scan
                    .correlations
                    .iter()
                    .find(|p| p.left == left && p.right == right)
                    .context("missing training correlation")?;
                let expected = if left == "h" || right == "h" {
                    observed_h
                } else {
                    rows
                };
                ensure!(
                    p.pairs == expected && (-1.0..=1.0).contains(&p.pearson),
                    "invalid correlation for {left} and {right}"
                );
            }
        }
        let mut rate = Group {
            title,
            bars: vec![],
        };
        let mut ram = Group {
            title,
            bars: vec![],
        };
        let values = medians(&scan.trials, scan.correlations.len())?;
        for (label, result) in ["Summary", "+ 6 pairs"].into_iter().zip(values) {
            rate.bars.push((
                label,
                f64::from(rows + scan.comparison.rows) / result.wall_seconds / 1e6,
            ));
            ram.bars.push((
                label,
                result.peak_at_exit_bytes.context("missing scan peak")? as f64 / 1_048_576.,
            ));
        }
        rates.push(rate);
        memory.push(ram);
    }
    Ok(vec![
        (
            "scan-rate",
            panel(
                "CSV scan rate",
                "Million rows/s · median of 3 processes",
                true,
                2,
                &rates,
            )?,
        ),
        (
            "scan-ram",
            panel(
                "CSV scan RAM",
                "Peak RSS · MiB · median of 3 processes",
                false,
                2,
                &memory,
            )?,
        ),
    ])
}
