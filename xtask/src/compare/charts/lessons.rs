//! Present per-lesson measurements from one complete native notebook run.
use super::{Group, check_mib, panel};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fmt::Write, path::Path};

#[derive(Deserialize)]
struct Lesson {
    lesson: String,
    fits: usize,
    charts: usize,
    elapsed_seconds: f64,
    peak_rss_bytes: u64,
    peak_rss_mib: f64,
}

// The short names fit next to the bars. Keep the full titles in the table.
const LESSONS: &[(&str, &str, &str, usize, usize)] = &[
    ("classification", "01 Iris", "🌸 Classification", 2, 2),
    ("regression", "02 MPG", "🚗 Regression", 1, 3),
    ("counts", "03 Counts", "🚲 Counts", 1, 2),
    ("intervals", "04 Intervals", "🐚 Intervals", 3, 1),
    ("ranking", "05 Ranking", "🍽️ Ranking", 6, 3),
    ("retrieval", "06 Retrieval", "📚 Retrieval", 1, 2),
    ("tuning", "07 Tuning", "🎛️ Tuning", 12, 1),
    ("decisions", "08 Alerts", "🔔 Decisions", 6, 1),
    ("retail", "09 Retail", "🛒 Retail", 1, 4),
    ("clicks", "10 Clicks", "🖱️ Clicks", 1, 5),
    ("candidates", "11 Pools", "🕰️ Candidates", 1, 4),
    ("hybrid", "12 Hybrid", "🫖 Hybrid", 1, 5),
    ("msweb", "13 Web", "🖥️ Microsoft Web", 2, 6),
    ("confidence", "14 Letters", "🔤 Confidence", 1, 5),
    ("links", "15 Links", "✂️ Links", 1, 3),
    ("repeats", "16 Repeats", "☕ Repeats", 1, 3),
    ("robust", "17 Robust", "🐚 Robust regression", 24, 3),
    ("diversity", "18 Variety", "⏰ Diversity", 1, 3),
    ("similar", "19 Similar", "🔤 Similar letters", 1, 3),
    ("digits", "20 Digits", "🔢 Handwritten digits", 1, 4),
    ("suffix", "21 History", "🧩 Click history", 1, 3),
    ("shuffle", "22 Shuffle", "🚲 Shuffle blocks", 9, 3),
    ("energy", "23 Energy", "⚡ Appliance forecasts", 1, 4),
    ("motion", "24 Motion", "📱 Phone activities", 1, 4),
    ("spam", "25 Spam", "📬 Spambase", 1, 3),
    ("bank", "26 Calls", "☎️ Bank Marketing", 1, 4),
    ("shoppers", "27 Shoppers", "🛍️ Similar shoppers", 2, 1),
    ("airfoil", "28 Airfoil", "🪽 Airfoil noise", 2, 2),
    ("headlines", "29 Headlines", "🗞️ Headlines", 2, 1),
    ("reviews", "30 Reviews", "🍲 Reviews", 2, 1),
    ("buckets", "31 Buckets", "🏷️ Hash buckets", 3, 3),
    ("ramps", "32 Ramps", "🪽 Numeric ramps", 3, 1),
    ("ensemble", "33 Mean", "🪶 Three predictions", 3, 2),
    ("bookmarks", "34 Marks", "🔖 Bookmarks", 1, 2),
    ("listeners", "35 Votes", "🔔 Listeners", 2, 2),
    ("stops", "36 Stops", "🚏 Bus stops", 7, 3),
    ("harbor", "37 Harbor", "⚓ Harbor", 0, 2),
    ("petals", "38 Petals", "🌺 Petals", 4, 3),
    ("trolley", "39 Trolley", "🛒 Trolley", 0, 2),
    ("spool", "40 Spool", "🧵 Spool", 0, 3),
    ("kettle", "41 Kettle", "🫖 Kettle", 2, 3),
    ("snap", "42 Snap", "🃏 Snap", 0, 3),
    ("prism", "43 Prism", "🔎 Prism", 1, 3),
];

const ARCHIVE: &str = "notebooks-prism.csv";

fn overview(rows: &[Lesson]) -> Result<String> {
    let largest = |value: fn(&Lesson) -> f64| {
        rows.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| value(a).total_cmp(&value(b)))
            .map(|(i, row)| (LESSONS[i].2, value(row)))
            .context("empty notebook run")
    };
    let (slowest, seconds) = largest(|r| r.elapsed_seconds)?;
    let (highest, mib) = largest(|r| r.peak_rss_mib)?;
    let total = rows.iter().map(|r| r.elapsed_seconds).sum::<f64>();
    let count = rows.len();
    let fits = rows.iter().map(|r| r.fits).sum::<usize>();
    let charts = rows.iter().map(|r| r.charts).sum::<usize>();
    Ok(format!(
        "<!-- ANCHOR: overview -->
In [one run](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/{ARCHIVE})
on an Apple M5 Pro, the **{count} lessons** took **{total:.2} s** in total
for **{fits} fits** and **{charts} lesson charts**.
**{slowest}** took the longest at **{seconds:.2} s**.
**{highest}** had the highest peak RAM at **{mib:.2} MiB**.
<!-- ANCHOR_END: overview -->\n"
    ))
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let path = data.join(ARCHIVE);
    ensure!(
        crate::compare::digest(&path)?
            == "e22fa12f5e4000e46d0e5692ac5995116aae5cf59a2f27cadfc2b4c54e1ae465",
        "notebook measurements differ from the verified suite"
    );
    let rows = csv::Reader::from_path(path)?
        .deserialize()
        .collect::<csv::Result<Vec<Lesson>>>()?;
    ensure!(rows.len() == LESSONS.len(), "incomplete notebook suite");
    let mut table = String::from(
        "| Lesson | Fits | Charts | Seconds ↓ | Peak RAM ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    // The individual chapters quote the same run as the complete table.
    let mut costs = overview(&rows)?;
    for (i, (row, &(name, _, label, fits, charts))) in rows.iter().zip(LESSONS).enumerate() {
        let seconds = row.elapsed_seconds;
        ensure!(
            row.lesson == name
                && row.fits == fits
                && row.charts == charts
                && seconds.is_finite()
                && seconds > 0.,
            "unexpected lesson measurement: {name}"
        );
        check_mib(row.peak_rss_bytes, row.peak_rss_mib)?;
        writeln!(
            table,
            "| {label} | {fits} | {charts} | {seconds:.2} | {:.2} MiB |",
            row.peak_rss_mib
        )?;
        writeln!(
            costs,
            "<!-- ANCHOR: {name} -->\n[Lesson {}](notebooks.md#time-and-memory) · **{seconds:.2} s** elapsed · **{:.2} MiB** peak RAM · Apple M5 Pro, excluding compilation.\n<!-- ANCHOR_END: {name} -->",
            i + 1,
            row.peak_rss_mib
        )?;
    }
    super::generated("design/lesson-times.md", &table, write)?;
    super::generated("design/lesson-costs.md", &costs, write)?;
    let groups = |value: fn(&Lesson) -> f64| {
        [
            ("Foundations · 14 fits", 0..6),
            ("Model selection and alerts · 18 fits", 6..8),
            ("Recommendations · 6 fits", 8..13),
            ("Probability calibration · 1 fit", 13..14),
            ("Product links and discovery · 2 fits", 14..16),
            ("Regression losses · 24 fits", 16..17),
            ("Variety and neighbors · 3 fits", 17..20),
            ("Click history · 1 network fit", 20..21),
            ("Shuffle blocks · 9 fits", 21..22),
            ("Time and motion · 2 fits", 22..24),
            ("Messages and calls · 2 fits", 24..26),
            ("Similar shoppers · 2 fits", 26..27),
            ("Airfoil noise · 2 fits", 27..28),
            ("Sparse text · 4 fits", 28..30),
            ("Repeat purchases · 3 fits", 30..31),
            ("Numeric ramps · 3 fits", 31..32),
            ("Prediction averaging · 3 fits", 32..33),
            ("Scoring a ranked list · 1 fit", 33..34),
            ("Evaluation weights · 2 fits", 34..35),
            ("Grouped cross-validation · 7 fits", 35..36),
            ("Headline search · 2 indexes, 0 fits", 36..37),
            ("Shared and separate models · 4 fits", 37..38),
            ("Eligible products · 0 fits", 38..40),
            ("Weekly forecasts · 2 fits", 40..41),
            ("Buyer reach · 2 graphs, 0 fits", 41..42),
            ("Shared calibration · 1 network fit", 42..43),
        ]
        .map(|(title, range)| Group {
            title,
            bars: range.map(|i| (LESSONS[i].1, value(&rows[i]))).collect(),
        })
    };
    let scope = "One fresh process per lesson · Apple M5 Pro";
    Ok(vec![
        (
            "lessons-time",
            panel(
                "Lesson time (s)",
                scope,
                false,
                2,
                &groups(|r| r.elapsed_seconds),
            )?,
        ),
        (
            "lessons-ram",
            panel(
                "Peak RAM (MiB)",
                scope,
                false,
                2,
                &groups(|r| r.peak_rss_mib),
            )?,
        ),
    ])
}
