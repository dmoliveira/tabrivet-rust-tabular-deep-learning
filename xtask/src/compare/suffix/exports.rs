//! Change the writer, not the models. Run the same seed-42 validation exports
//! through both CLIs and keep the two warm-ups per mode for byte checks only.
use super::{
    MODES, NAMES, QUERIES, SEEDS, Study, Timing, digest, measure::Run, read_json, valid_hash,
};
use crate::compare::{
    report::median,
    save,
    trials::{self, SIDES},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct Args {
    /// A separate copy of the previous release CLI, outside Cargo's rebuild path.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Verify the published comparison against the saved suffix predictions.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-exports.json";
const AUDITED: [(&str, &str); 2] = [
    (
        FILE,
        "d2d2e43fed3bdd6bdaa2c7fd3c862d1c486da260520cffb8479145bc60cd2262",
    ),
    (
        "native-exports-repeat.json",
        "3e524d37af3e9128511b06d060ddc1acc9d8b1e38ec83fbea57ac2db5e53413a",
    ),
];

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    timing: Timing,
    csv_bytes: u64,
    csv_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Group {
    mode: String,
    samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Record {
    previous_sha256: String,
    current_sha256: String,
    inputs_sha256: Vec<String>,
    network_content_sha256: String,
    history_content_sha256: String,
    rows: usize,
    threads: usize,
    batch_size: usize,
    exports: [Group; 3],
}

pub(in crate::compare) struct Summary {
    pub name: &'static str,
    pub csv_bytes: u64,
    pub load_ms: [f64; 2],
    pub stats: trials::Comparison,
}

impl Group {
    fn summary(&self, name: &'static str) -> Result<Summary> {
        let stats = trials::compare(
            self.samples
                .iter()
                .map(|s| (&s.timing.trial, s.timing.predict_seconds)),
        )?;
        // compare() verified the entire schedule, including the two leading warm-ups.
        let first = &self.samples[0];
        ensure!(first.csv_bytes > 0 && valid_hash(&first.csv_sha256));
        ensure!(valid_hash(&first.timing.probabilities_sha256));
        for sample in &self.samples {
            let t = &sample.timing;
            ensure!(
                t.load_seconds > 0.
                    && t.load_seconds + t.predict_seconds <= t.trial.wall_seconds()
                    && t.probabilities_sha256 == first.timing.probabilities_sha256
                    && sample.csv_bytes == first.csv_bytes
                    && sample.csv_sha256 == first.csv_sha256,
                "inconsistent {name} timing or CSV"
            );
        }
        let load_ms = SIDES.map(|side| {
            let mut times: Vec<_> = self.samples[SIDES.len()..]
                .iter()
                .filter(|s| s.timing.trial.mode() == side)
                .map(|s| s.timing.load_seconds * 1e3)
                .collect();
            median(&mut times)
        });
        Ok(Summary {
            name,
            csv_bytes: first.csv_bytes,
            load_ms,
            stats,
        })
    }
}

fn verify(record: &Record, archive: bool, reference: &Study) -> Result<Vec<Summary>> {
    ensure!(
        valid_hash(&record.previous_sha256)
            && valid_hash(&record.current_sha256)
            && record.previous_sha256 != record.current_sha256
            && valid_hash(&record.network_content_sha256)
            && (!archive || record.network_content_sha256 == reference.fits[0].network.sha256)
            && record.history_content_sha256 == reference.history.sha256
            && record.inputs_sha256 == reference.inputs_sha256
            && record.rows == QUERIES
            && record.threads == reference.threads
            && record.batch_size == reference.batch_size
    );
    record
        .exports
        .iter()
        .zip(MODES)
        .zip(NAMES)
        .map(|((group, mode), name)| {
            ensure!(group.mode == mode);
            let summary = group.summary(name)?;
            // Local refits on another CPU can round differently. The published run
            // must also reproduce every bit of the original study's probabilities.
            if archive {
                ensure!(
                    group.samples[0].timing.probabilities_sha256 == reference.timing_hash(mode)?
                );
            }
            Ok(summary)
        })
        .collect()
}

pub(in crate::compare) fn archived(dir: &Path, reference: &Study) -> Result<[Vec<Summary>; 2]> {
    let [a, b] = AUDITED.map(|(name, hash)| -> Result<Record> {
        let path = dir.join(name);
        ensure!(digest(&path)? == hash, "changed exports archive: {name}");
        Ok(serde_json::from_value(read_json(&path)?)?)
    });
    let (a, b) = (a?, b?);
    let first = verify(&a, true, reference)?;
    let repeat = verify(&b, true, reference)?;
    ensure!(
        a.previous_sha256 == b.previous_sha256
            && a.current_sha256 == b.current_sha256
            && a.exports.iter().zip(&b.exports).all(|(one, two)| {
                one.samples[0].csv_sha256 == two.samples[0].csv_sha256
                    && one.samples[0].csv_bytes == two.samples[0].csv_bytes
            }),
        "repeat changed workers or CSV bytes"
    );
    Ok([first, repeat])
}

fn measure(previous: &Path, reference: &Study) -> Result<PathBuf> {
    let previous = previous.canonicalize()?;
    let previous_sha256 = digest(&previous)?;
    let current = crate::build("tabrivet", true)?;
    let current_sha256 = digest(&current)?;
    ensure!(
        digest(&previous)? == previous_sha256 && previous_sha256 != current_sha256,
        "provide a distinct, stable previous release CLI"
    );
    let mut run = Run::new("exports.", current.clone(), None)?;
    let seed = SEEDS[0];
    let rule = &reference.grid[reference.rule];
    let history = run.fit_history(&reference.size, rule, &reference.inputs_sha256[1])?;
    ensure!(
        history.sha256 == reference.history.sha256,
        "history model changed"
    );
    let (network, _) = run.fit_network(seed, &reference.inputs_sha256)?;
    let mut record = Record {
        previous_sha256,
        current_sha256,
        inputs_sha256: reference.inputs_sha256.clone(),
        network_content_sha256: network.sha256.clone(),
        history_content_sha256: history.sha256,
        rows: QUERIES,
        threads: reference.threads,
        batch_size: reference.batch_size,
        exports: MODES.map(|mode| Group {
            mode: mode.into(),
            samples: vec![],
        }),
    };
    for group in &mut record.exports {
        let mode = &group.mode;
        println!("{mode} · two warm-ups and six alternating pairs");
        for (round, side) in trials::schedule(&SIDES) {
            run.cli.clone_from(if side == SIDES[0] {
                &previous
            } else {
                &current
            });
            let csv = run.dir.join(format!("{mode}-{round}-{side}.csv"));
            let (timing, _) = run
                .export(seed, mode, (round, side), &csv, reference, &network)
                .with_context(|| format!("{mode} {side} round {round}"))?;
            let sample = Sample {
                timing,
                csv_bytes: csv.metadata()?.len(),
                csv_sha256: digest(&csv)?,
            };
            if let Some(first) = group.samples.first() {
                ensure!(
                    sample.csv_sha256 == first.csv_sha256,
                    "CSV differs: {}",
                    csv.display()
                );
            }
            group.samples.push(sample);
        }
        if group.samples[0].timing.probabilities_sha256 != reference.timing_hash(mode)? {
            println!("{mode}: local probabilities differ from the published build");
        }
    }
    run.check_inputs(&record.inputs_sha256)?;
    ensure!(
        digest(&previous)? == record.previous_sha256 && digest(&current)? == record.current_sha256,
        "CLI changed during export"
    );
    save(&run.dir.join(FILE), &serde_json::to_value(record)?)?;
    Ok(run.dir)
}

pub fn run(args: Args) -> Result<()> {
    let results = Path::new("benchmarks/results");
    let (reference, _) = super::verify(results, true)?;
    println!(
        "{QUERIES} validation visitors · seed {} · lower time and peak RAM are better",
        SEEDS[0]
    );
    if args.archive {
        for (name, summaries) in ["First", "Repeat"]
            .into_iter()
            .zip(archived(results, &reference)?)
        {
            println!("{name} session");
            print(&summaries);
        }
    } else {
        let dir = measure(
            args.previous.as_deref().context("missing --previous")?,
            &reference,
        )?;
        let record = serde_json::from_value(read_json(&dir.join(FILE))?)?;
        print(&verify(&record, false, &reference)?);
    }
    Ok(())
}

fn print(summaries: &[Summary]) {
    for s in summaries {
        println!(
            "{} · {} CSV bytes · load {:.2} → {:.2} ms",
            s.name, s.csv_bytes, s.load_ms[0], s.load_ms[1]
        );
        s.stats.print("predict");
    }
}
