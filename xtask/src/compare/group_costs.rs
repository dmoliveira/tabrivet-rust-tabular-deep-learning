//! Price a group breakdown against the same build's overall report.
//! A historical overall-only control also checks for regressions.
mod collect;

use super::{
    digest, read_json,
    trials::{self, Comparison, Trial},
    valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-group-costs.json";
const MODES: [&str; 3] = ["previous", "overall", "grouped"];

#[derive(clap::Args)]
pub struct Args {
    /// Separate inference-only CLI, e.g. from 0c6fc8c. Fit the bundled recipes afresh.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Verify the published observations or a local run (including its full reports).
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    recipe: &'static str,
    input: &'static str,
    key: &'static str,
    rows: usize,
    groups: usize,
    binary: bool,
}

const BANK: Case = Case {
    name: "Bank",
    recipe: "examples/bank/classifier.yaml",
    input: "examples/bank/validation.csv",
    key: "day_of_week",
    rows: 8238,
    groups: 5,
    binary: true,
};
const CASES: [Case; 5] = [
    BANK,
    Case {
        name: "Motion",
        recipe: "examples/motion/classifier.yaml",
        input: "examples/motion/validation.csv",
        key: "subject",
        rows: 1390,
        groups: 4,
        binary: false,
    },
    Case {
        name: "MSNBC",
        recipe: "examples/msnbc/next.yaml",
        input: "examples/msnbc/test.csv",
        key: "lag1",
        rows: 37_276,
        groups: 17,
        binary: false,
    },
    Case {
        name: "Reviews",
        recipe: "examples/reviews/triples.yaml",
        input: "examples/reviews/grouped.csv",
        key: "focus",
        rows: 6,
        groups: 2,
        binary: true,
    },
    Case {
        name: "Bank × 128",
        rows: 128 * BANK.rows,
        ..BANK
    },
];

impl Case {
    fn text(self) -> bool {
        self.name == "Reviews"
    }
    fn repeated(self) -> bool {
        self.rows > BANK.rows && self.key == BANK.key
    }
    fn batch(self) -> usize {
        if self.text() { 128 } else { 512 }
    }
}

#[derive(Serialize, Deserialize)]
struct Workload {
    name: String,
    group_by: String,
    groups: usize,
    rows: usize,
    batch_size: usize,
    input_sha256: String,
    recipe_sha256: String,
    content_sha256: String,
    overall_sha256: String,
    grouped_sha256: String,
    trials: Vec<Trial>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    previous_sha256: String,
    current_sha256: String,
    workloads: Vec<Workload>,
}

pub(super) struct Summary {
    pub name: &'static str,
    pub rows: usize,
    pub control: Comparison,
    pub breakdown: Comparison,
}

fn verify(study: &Study, local: Option<&Path>) -> Result<Vec<Summary>> {
    ensure!(
        valid_hash(&study.previous_sha256)
            && valid_hash(&study.current_sha256)
            && study.previous_sha256 != study.current_sha256
            && study.workloads.len() == CASES.len(),
        "expected two distinct builds and five inputs"
    );
    let mut summaries = Vec::new();
    for (w, case) in study.workloads.iter().zip(CASES) {
        let input = if case.repeated() {
            ensure!(w.content_sha256 == study.workloads[0].content_sha256);
            "7bd0335e812dc37b28ffcb216bce38bb01fdd2a0b4c4bbc49169903f344d5d66".into()
        } else {
            digest(Path::new(case.input))?
        };
        ensure!(
            w.name == case.name
                && w.group_by == case.key
                && w.groups == case.groups
                && w.rows == case.rows
                && w.batch_size == case.batch()
                && w.input_sha256 == input
                && w.recipe_sha256 == digest(Path::new(case.recipe))?
                && valid_hash(&w.content_sha256)
                && valid_hash(&w.overall_sha256)
                && valid_hash(&w.grouped_sha256),
            "changed {} inputs or report identity",
            case.name
        );
        if let Some(dir) = local {
            let path = dir.join(format!("{}.json", case.name));
            let report = read_json(&path)?;
            ensure!(
                digest(&path)? == w.grouped_sha256
                    && collect::fingerprint(&report["overall"])? == w.overall_sha256
                    && report["overall"]["rows"] == case.rows
                    && report["groups"].as_array().map(Vec::len) == Some(case.groups),
                "changed {} report",
                case.name
            );
        }
        let compare = |pair| {
            trials::compare_pair(w.trials.iter().map(|t| (t, t.wall_seconds())), &MODES, pair)
        };
        summaries.push(Summary {
            name: case.name,
            rows: case.rows,
            control: compare(["previous", "overall"])?,
            breakdown: compare(["overall", "grouped"])?,
        });
    }
    Ok(summaries)
}

pub(super) fn archived(dir: &Path) -> Result<Vec<Summary>> {
    let path = dir.join(FILE);
    let published = dir == Path::new(RESULTS);
    if published {
        ensure!(
            digest(&path)? == "72ccbe07a5b478d11f3ce2a43096d3989616434db7580a4a5b34a50490d22522",
            "changed published group measurements"
        );
    }
    verify(
        &serde_json::from_value(read_json(&path)?)?,
        (!published).then_some(dir),
    )
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::measure(&args.previous.context("missing --previous")?)?,
    };
    println!("Wall time and peak RAM ↓ · median of six rounds after warm-up");
    for s in archived(&dir)? {
        println!("{} · {} rows", s.name, s.rows);
        for (title, pair) in [
            ("previous → overall", s.control),
            ("overall → grouped", s.breakdown),
        ] {
            println!(
                "  {title}: {:.3} → {:.3} ms · {} → {} MiB · paired {:+.3} ms ({}/6 faster)",
                pair.previous.wall_ms,
                pair.current.wall_ms,
                trials::format_mib(pair.previous.peak_mib),
                trials::format_mib(pair.current.peak_mib),
                pair.paired_wall_ms,
                pair.wall_faster
            );
        }
    }
    Ok(())
}
