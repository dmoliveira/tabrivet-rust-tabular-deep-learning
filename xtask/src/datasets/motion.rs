//! UCI HAR: construct simple time-domain features from the inertial signals.
//! Adjacent windows overlap, so hold out whole people, never random rows.
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeSet,
    fmt::Write,
    fs,
    io::{self, BufRead, BufReader, Read, Seek},
    path::Path,
};

#[path = "../../../src/features/signal.rs"]
mod signal;

const CHANNELS: [&str; 9] = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
];

fn ids(zip: &mut zip::ZipArchive<fs::File>, name: &str) -> Result<Vec<u8>> {
    let mut text = String::new();
    zip.by_name(&format!("UCI HAR Dataset/{name}"))?
        .read_to_string(&mut text)?;
    text.split_whitespace().map(|v| Ok(v.parse()?)).collect()
}

pub fn motion(root: &Path) -> Result<()> {
    let file = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
        "MOTION_ARCHIVE",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
    )?;
    let mut outer = zip::ZipArchive::new(file)?;
    // Seek in a temporary file rather than buffering a 61 MB nested archive.
    let mut inner = super::scratch(root)?;
    io::copy(&mut outer.by_name("UCI HAR Dataset.zip")?, &mut inner)?;
    inner.rewind()?;
    let mut zip = zip::ZipArchive::new(inner)?;
    let mut header = "subject,activity".to_owned();
    for channel in CHANNELS {
        for stat in ["mean", "std", "min", "max"] {
            write!(header, ",{channel}_{stat}")?;
        }
    }
    header.push('\n');
    let mut splits = std::array::from_fn(|_| header.clone());
    let mut counts = [[0usize; 6]; 3];
    let mut people = BTreeSet::new();
    for (part, n) in [("train", 7352), ("test", 2947)] {
        let subjects = ids(&mut zip, &format!("{part}/subject_{part}.txt"))?;
        let activities = ids(&mut zip, &format!("{part}/y_{part}.txt"))?;
        ensure!(subjects.len() == n && activities.len() == n);
        let distinct: BTreeSet<_> = subjects.iter().copied().collect();
        ensure!(
            people.is_disjoint(&distinct),
            "person present in both source files"
        );
        people.extend(&distinct);
        let validation: Vec<_> = distinct.iter().copied().skip(4).step_by(5).collect();
        if part == "train" {
            ensure!(distinct.len() == 21 && validation == [7, 16, 23, 29]);
        } else {
            ensure!(distinct == BTreeSet::from([2, 4, 9, 10, 12, 13, 18, 20, 24]));
        }

        // Read one channel at a time, keeping only 36 summaries per window.
        let mut features = vec![[0_f32; 36]; n];
        let mut line = String::new();
        for (j, channel) in CHANNELS.iter().enumerate() {
            let name = format!("UCI HAR Dataset/{part}/Inertial Signals/{channel}_{part}.txt");
            let mut input = BufReader::new(zip.by_name(&name)?);
            for row in &mut features {
                line.clear();
                input.read_line(&mut line)?;
                let mut values = line.split_ascii_whitespace();
                let mut samples = [0.; 128];
                for x in &mut samples {
                    *x = values.next().context("short signal window")?.parse()?;
                }
                ensure!(values.next().is_none(), "long signal window");
                let s = signal::SignalStats::from_samples(&samples)?;
                row[4 * j..4 * j + 4].copy_from_slice(&[s.mean, s.std, s.min, s.max]);
            }
            ensure!(input.fill_buf()?.is_empty(), "extra rows in {name}");
        }
        for ((id, activity), row) in subjects.into_iter().zip(activities).zip(features) {
            let split = if part == "test" {
                2
            } else {
                usize::from(validation.contains(&id))
            };
            ensure!((1..=6).contains(&activity));
            let label = activity - 1;
            counts[split][usize::from(label)] += 1;
            let out = &mut splits[split];
            write!(out, "{id},{label}")?;
            for value in row {
                write!(out, ",{value}")?;
            }
            out.push('\n');
        }
    }
    ensure!(people.into_iter().eq(1..=30));
    ensure!(
        counts
            == [
                [1006, 871, 790, 1041, 1110, 1144],
                [220, 202, 196, 245, 264, 263],
                [496, 471, 420, 491, 532, 537],
            ],
        "unexpected activity counts"
    );
    fs::create_dir_all(root)?;
    super::save(root, "motion", ["train", "validation", "test"], splits)
}
