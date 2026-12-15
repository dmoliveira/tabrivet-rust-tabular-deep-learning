//! Compare frozen text lookups on the same model files, documents and rows.
//! The in-memory encoder and streaming exporter run in separate processes.
pub(crate) mod calls;
mod sources;

use super::{
    digest, read_json, save,
    trials::{self, SIDES, Trial},
    valid_hash,
};
use crate::{artifact, output_dir, replay::timed};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sources::{Case, cases};
use std::{
    env::consts::EXE_SUFFIX,
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-text-speed.json";
const BATCH: usize = 128;
const AUDITED: [(&str, &str); 3] = [
    (
        "native-text-speed-index.json",
        "256ca09c83f22ff51fa865651f70ca4ff3139ae340da1fa4f8bd80d6ab989d4a",
    ),
    (
        FILE,
        "9844976288280190289a26aacd45a44ecc62dc054a5bfee033049576c9cd3d9c",
    ),
    (
        "native-text-batch.json",
        "e776de203b46f673e6db46d9aa751bbd6d5384d433ad9befc67742c70a725c89",
    ),
];

#[derive(clap::Args)]
pub struct Args {
    /// Previous release directory containing tabrivet and examples/encode.
    #[arg(long, required_unless_present = "archive")]
    previous: Option<PathBuf>,
    /// Lesson 30 directory with words/ and triples/ models.
    #[arg(long, required_unless_present = "archive")]
    reviews: Option<PathBuf>,
    /// Local validation run of `cargo xtask sentiment`.
    #[arg(long, required_unless_present = "archive")]
    sentiment: Option<PathBuf>,
    /// Local validation run of `cargo xtask topics`.
    #[arg(long, required_unless_present = "archive")]
    topics: Option<PathBuf>,
    /// Replay published measurements offline, or specify a local run directory.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with_all=["previous","reviews","sentiment","topics"])]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Workers {
    cli_sha256: String,
    encode_sha256: String,
}

fn binary(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}{EXE_SUFFIX}"))
}

fn workers(dir: &Path) -> Result<Workers> {
    Ok(Workers {
        cli_sha256: digest(&binary(dir, "tabrivet"))?,
        encode_sha256: digest(&binary(dir, "examples/encode"))?,
    })
}

#[derive(Serialize, Deserialize)]
struct Encoding {
    #[serde(flatten)]
    trial: Trial,
    load_seconds: f64,
    encode_seconds: f64,
    csr_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Export {
    #[serde(flatten)]
    trial: Trial,
    elapsed_seconds: f64,
    lookup_bytes: usize,
    csv_bytes: u64,
    csv_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Group {
    case: Case,
    model_file_sha256: String,
    encodings: Vec<Encoding>,
    exports: Vec<Export>,
}

#[derive(Serialize, Deserialize)]
struct Record {
    previous: Workers,
    current: Workers,
    batch_size: usize,
    groups: Vec<Group>,
}

pub(super) struct Summary {
    pub name: String,
    pub rows: usize,
    pub lookup_bytes: usize,
    pub load: trials::Comparison,
    pub encode: trials::Comparison,
    pub export: trials::Comparison,
}

impl Group {
    fn summary(&self) -> Result<Summary> {
        let load = trials::compare(self.encodings.iter().map(|e| (&e.trial, e.load_seconds)))?;
        let encode = trials::compare(self.encodings.iter().map(|e| (&e.trial, e.encode_seconds)))?;
        let export = trials::compare(self.exports.iter().map(|e| (&e.trial, e.elapsed_seconds)))?;
        let lookup_bytes = 8 * self.case.features;
        ensure!(
            valid_hash(&self.model_file_sha256)
                && self.encodings.iter().all(|e| {
                    e.load_seconds + e.encode_seconds <= e.trial.wall_seconds()
                        && e.csr_sha256 == self.case.csr_sha256
                }),
            "changed model, CSR or timing"
        );
        let first = &self.exports[0];
        ensure!(
            first.csv_bytes > 0
                && valid_hash(&first.csv_sha256)
                // The historical control predates indexing. For subsequent
                // changes the two binaries can both have the same index.
                && (first.lookup_bytes == 0 || first.lookup_bytes == lookup_bytes)
                && self.exports.iter().all(|e| {
                    let expected = if e.trial.mode() == SIDES[0] {
                        first.lookup_bytes
                    } else {
                        lookup_bytes
                    };
                    e.lookup_bytes == expected
                        && e.csv_sha256 == first.csv_sha256
                        && e.csv_bytes == first.csv_bytes
                }),
            "inconsistent index or prediction CSV"
        );
        Ok(Summary {
            name: self.case.name.clone(),
            rows: self.case.rows,
            lookup_bytes,
            load,
            encode,
            export,
        })
    }
}

fn verify(record: &Record) -> Result<Vec<Summary>> {
    let expected = cases()?;
    let (a, b) = (&record.previous, &record.current);
    ensure!(
        record.batch_size == BATCH
            && record.groups.len() == expected.len()
            && [a, b]
                .iter()
                .all(|w| valid_hash(&w.cli_sha256) && valid_hash(&w.encode_sha256))
            && a.cli_sha256 != b.cli_sha256
            && a.encode_sha256 != b.encode_sha256,
        "invalid builds, workloads or batch size"
    );
    let summaries = record
        .groups
        .iter()
        .zip(expected)
        .map(|(group, expected)| {
            ensure!(group.case == expected, "changed {} workload", expected.name);
            group.summary().with_context(|| expected.name)
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        record
            .groups
            .iter()
            .all(|g| (g.exports[0].lookup_bytes == 0)
                == (record.groups[0].exports[0].lookup_bytes == 0)),
        "inconsistent baseline index policy"
    );
    Ok(summaries)
}

pub(super) fn archived(dir: &Path) -> Result<[Vec<Summary>; 3]> {
    let [index, combined, batch] = AUDITED.map(|(name, sha)| -> Result<Record> {
        let path = dir.join(name);
        ensure!(digest(&path)? == sha, "changed text speed archive: {name}");
        Ok(serde_json::from_value(read_json(&path)?)?)
    });
    let (index, combined, batch) = (index?, combined?, batch?);
    let summaries = [verify(&index)?, verify(&combined)?, verify(&batch)?];
    // News was saved again. Its verified content (in Case) and predictions
    // must still match, even if the order of SafeTensors metadata changed.
    ensure!(
        index.previous == combined.previous
            && index.current != combined.current
            && index
                .groups
                .iter()
                .zip(&combined.groups)
                .zip(&batch.groups)
                .all(|((a, b), c)| {
                    a.model_file_sha256 == b.model_file_sha256
                        && a.exports[0].lookup_bytes == 0
                        && b.exports[0].lookup_bytes == 0
                        && c.exports[0].lookup_bytes == 8 * c.case.features
                        && [b, c].iter().all(|other| {
                            a.exports[0].csv_sha256 == other.exports[0].csv_sha256
                                && a.exports[0].csv_bytes == other.exports[0].csv_bytes
                        })
                }),
        "changed baseline, model files or predictions across comparisons"
    );
    Ok(summaries)
}

fn local(dir: &Path) -> Result<Vec<Summary>> {
    let record: Record = serde_json::from_value(read_json(&dir.join(FILE))?)?;
    let summaries = verify(&record)?;
    for group in record.groups {
        let case = &group.case;
        for (e, (round, side)) in group.exports.iter().zip(trials::schedule(&SIDES)) {
            let path = dir.join(format!("{}-{round}-{side}.csv", case.name));
            ensure!(
                path.metadata()?.len() == e.csv_bytes && digest(&path)? == e.csv_sha256,
                "changed CSV: {}",
                path.display()
            );
            if round == 0 && side == SIDES[0] {
                case.check_predictions(&path)?;
            }
        }
    }
    Ok(summaries)
}

fn measure(args: &Args, dirs: [&Path; 2], out: &Path, case: Case) -> Result<Group> {
    let (model, input, text) = case.paths(args)?;
    let model_file_sha256 = digest(&model)?;
    ensure!(digest(&input)? == case.input_sha256, "wrong input CSV");
    let mut encodings = vec![];
    let mut exports = vec![];
    for (round, side) in trials::schedule(&SIDES) {
        let dir = dirs[usize::from(side == SIDES[1])];
        let mut cmd = Command::new(binary(dir, "examples/encode"));
        cmd.arg(&model).arg(&input).arg(text);
        let job = timed(&cmd, None, 0)?;
        let r = &job["result"];
        ensure!(
            r["csr_sha256"] == case.csr_sha256
                && r["matrix"]["rows"] == case.rows
                && r["matrix"]["columns"] == case.features
                && r["matrix"]["nonzero"] == case.active_entries,
            "different CSR: {side}, round {round}"
        );
        encodings.push(Encoding {
            trial: Trial::new(round, side, &job)?,
            load_seconds: r["load_seconds"].as_f64().context("missing load time")?,
            encode_seconds: r["encode_seconds"]
                .as_f64()
                .context("missing encoding time")?,
            csr_sha256: case.csr_sha256.clone(),
        });
    }
    for (round, side) in trials::schedule(&SIDES) {
        let dir = dirs[usize::from(side == SIDES[1])];
        let csv = out.join(format!("{}-{round}-{side}.csv", case.name));
        let mut cmd = Command::new(binary(dir, "tabrivet"));
        cmd.args(["text", "predict"])
            .arg(&model)
            .arg(&input)
            .args(["--text", text, "--batch-size", &BATCH.to_string(), "-o"])
            .arg(&csv);
        let job = timed(&cmd, None, 0)?;
        let r = &job["result"];
        ensure!(
            r["content_sha256"] == case.content_sha256
                && r["input"]["sha256"] == case.input_sha256
                && r["input"]["rows"] == case.rows
                && r["output_rows"] == case.rows
                && r["features"] == case.features
                && r["empty_rows"] == case.empty_rows
                && r["active_entries"] == case.active_entries,
            "different model, CSV or active columns: {side}, round {round}"
        );
        if exports.is_empty() {
            // Every subsequent CSV, including the second warm-up, must be byte-identical.
            case.check_predictions(&csv)?;
        }
        exports.push(Export {
            trial: Trial::new(round, side, &job)?,
            elapsed_seconds: r["elapsed_seconds"]
                .as_f64()
                .context("missing export time")?,
            lookup_bytes: match r.get("lookup_bytes") {
                Some(n) => serde_json::from_value(n.clone())?,
                None => 0,
            },
            csv_bytes: csv.metadata()?.len(),
            csv_sha256: digest(&csv)?,
        });
    }
    ensure!(
        digest(&model)? == model_file_sha256 && digest(&input)? == case.input_sha256,
        "changed model or input"
    );
    let group = Group {
        case,
        model_file_sha256,
        encodings,
        exports,
    };
    group.summary()?;
    Ok(group)
}

fn collect(args: &Args) -> Result<Record> {
    let previous = args
        .previous
        .as_ref()
        .context("missing --previous")?
        .canonicalize()?;
    let before = workers(&previous)?;
    let cli = artifact(
        "tabrivet",
        &["--release", "--no-default-features", "--example", "encode"],
    )?;
    let current = cli.parent().context("missing release directory")?;
    let after = workers(current)?;
    ensure!(
        before == workers(&previous)?
            && before.cli_sha256 != after.cli_sha256
            && before.encode_sha256 != after.encode_sha256,
        "provide a separate, stable baseline release directory"
    );
    let dir = output_dir("text-speed.")?;
    println!("Saving measurements to {}", dir.display());
    let mut groups = vec![];
    for case in cases()? {
        let name = case.name.clone();
        println!("{name} · {} rows · {} columns", case.rows, case.features);
        groups.push(measure(args, [&previous, current], &dir, case).with_context(|| name)?);
    }
    ensure!(
        before == workers(&previous)? && after == workers(current)?,
        "changed binaries"
    );
    let record = Record {
        previous: before,
        current: after,
        batch_size: BATCH,
        groups,
    };
    save(&dir.join(FILE), &serde_json::to_value(&record)?)?;
    Ok(record)
}

fn print(summaries: &[Summary]) {
    for s in summaries {
        println!(
            "{} · {} rows · {} index bytes · load {:.1} → {:.1} µs",
            s.name,
            s.rows,
            s.lookup_bytes,
            s.load.previous.operation_ms * 1000.,
            s.load.current.operation_ms * 1000.
        );
        s.encode.print("encode");
        s.export.print("CLI");
    }
}

pub fn run(args: Args) -> Result<()> {
    println!("Six pairs after warm-ups · lower time and peak RAM are better");
    match args.archive {
        Some(dir) if dir == Path::new(RESULTS) => {
            let [index, combined, batch] = archived(&dir)?;
            println!("Index only");
            print(&index);
            println!("Index and faster loading");
            print(&combined);
            println!("Reusable row encoder · indexed baseline");
            print(&batch);
        }
        Some(dir) => print(&local(&dir)?),
        None => print(&verify(&collect(&args)?)?),
    }
    Ok(())
}
