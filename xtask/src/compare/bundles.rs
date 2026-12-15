//! Paired, cross-readable sparse model files. See benchmarks/bundles-protocol.md.
mod fixture;

use super::{
    digest, invoke, read_json, save,
    trials::{self, Comparison, SIDES, Trial},
    valid_hash,
};
use crate::{artifact, output_dir, replay::timed};
use anyhow::{Context, Result, ensure};
use fixture::{CASES, Fixture};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    env::consts::EXE_SUFFIX,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-bundles.json";
const AUDITED: &str = "74efcba14733ff4c380f1ae03499e173b93d97eb4c939c1ebead7913ebc43a02";
const READERS: [&str; 3] = [SIDES[0], SIDES[1], "inspect"];

#[derive(clap::Args)]
pub struct Args {
    /// Separate copy of the earlier `bundle` release example.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Verify published measurements offline or replay a local run directory.
    #[arg(long, num_args = 0..=1, default_missing_value = RESULTS)]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    previous_sha256: String,
    current_sha256: String,
    cli_sha256: String,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
struct Case {
    fixture: Fixture,
    model_file_sha256: String,
    saves: Vec<Sample>,
    reads: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    result: Value,
}

impl Sample {
    fn measure(cmd: &Command, round: usize, mode: &str) -> Result<Self> {
        let mut job = timed(cmd, None, 0)?;
        Ok(Self {
            trial: Trial::new(round, mode, &job)?,
            result: job["result"].take(),
        })
    }

    fn observation(&self) -> (&Trial, f64) {
        (
            &self.trial,
            self.result["elapsed_seconds"].as_f64().unwrap_or_default(),
        )
    }
}

pub(super) struct Summary {
    pub name: String,
    pub bytes: u64,
    pub parameters: u64,
    pub series: [Vec<Measurement>; 5],
    pub save: Comparison,
    pub load: Comparison,
    pub inspect: Comparison,
}

/// Compact measurements in round order for the offline comparison.
#[derive(Serialize)]
pub(super) struct Measurement {
    peak: Option<u64>,
    operation: f64,
    wall: f64,
}

fn series(samples: &[Sample], mode: &str) -> Vec<Measurement> {
    samples
        .iter()
        .filter(|s| s.trial.mode() == mode)
        .skip(1) // the validated schedule starts with one warm-up per mode
        .map(|s| Measurement {
            peak: s.trial.peak_at_exit_bytes(),
            operation: s.observation().1,
            wall: s.trial.wall_seconds(),
        })
        .collect()
}

// The worker samples its own peak before writing its report. The supervisor
// observes the high-water mark at exit. Either OS counter can be unavailable.
fn check_worker(result: &Value, exit: Option<u64>) -> Result<()> {
    let time = result["elapsed_seconds"]
        .as_f64()
        .context("missing worker time")?;
    ensure!(
        time > 0. && Duration::try_from_secs_f64(time).is_ok(),
        "invalid worker time"
    );
    let bytes: Option<u64> = serde_json::from_value(
        result
            .get("peak_rss_bytes")
            .context("missing process memory")?
            .clone(),
    )?;
    ensure!(
        bytes != Some(0)
            && bytes
                .zip(exit)
                .is_none_or(|(worker, total)| worker <= total),
        "inconsistent worker and exit peaks"
    );
    if let Some(mib) = result.get("peak_rss_mib") {
        let expected = bytes.map(|n| (n as f64 * 100. / 1_048_576.).round_ties_even() / 100.);
        ensure!(
            mib == &serde_json::to_value(expected)?,
            "inconsistent peak MiB"
        );
    }
    Ok(())
}

impl Case {
    fn verify(&self, local: Option<&Path>) -> Result<Summary> {
        let save = trials::compare(self.saves.iter().map(Sample::observation))?;
        let compare =
            |pair| trials::compare_pair(self.reads.iter().map(Sample::observation), &READERS, pair);
        let load = compare(SIDES)?;
        let inspect = compare([SIDES[1], READERS[2]])?;
        ensure!(
            valid_hash(&self.model_file_sha256),
            "invalid model file hash"
        );
        let expected = self.fixture.inspection(local, &self.model_file_sha256)?;
        let bytes = expected["artifact_bytes"].as_u64().context("file length")?;
        for s in self.saves.iter().chain(&self.reads) {
            check_worker(&s.result, s.trial.peak_at_exit_bytes())?;
        }
        // The full schedule above starts with a warm-up of the old reader.
        let probe = &self.reads[0].result["probabilities"];
        self.fixture.check_probe(probe)?;
        let dimensions =
            |r: &Value| r["parameters"] == expected["parameters"] && r["artifact_bytes"] == bytes;
        for sample in &self.saves {
            let r = &sample.result;
            check_worker(&r["cross_read"], None)?;
            ensure!(
                dimensions(r)
                    && r["content_sha256"] == expected["content_sha256"]
                    && dimensions(&r["cross_read"])
                    && r["cross_read"]["probabilities"] == *probe,
                "changed saved model or cross-build prediction"
            );
        }
        for s in &self.reads {
            if s.trial.mode() == READERS[2] {
                ensure!(
                    s.result.get("peak_rss_mib").is_some(),
                    "missing inspection peak MiB"
                );
                for (key, value) in expected.as_object().context("inspection")? {
                    ensure!(s.result[key] == *value, "changed inspection: {key}");
                }
            } else {
                ensure!(
                    dimensions(&s.result) && s.result["probabilities"] == *probe,
                    "changed loaded model or prediction"
                );
            }
        }
        Ok(Summary {
            name: self.fixture.label(),
            bytes,
            parameters: expected["parameters"].as_u64().context("parameter count")?,
            series: [
                series(&self.saves, SIDES[0]),
                series(&self.saves, SIDES[1]),
                series(&self.reads, READERS[0]),
                series(&self.reads, READERS[1]),
                series(&self.reads, READERS[2]),
            ],
            save,
            load,
            inspect,
        })
    }
}

fn measure(fixture: Fixture, root: &Path, bins: [&Path; 2], cli: &Path) -> Result<Case> {
    println!("{}", fixture.label());
    let model = fixture.path(root);
    let mut saves = vec![];
    for (round, mode) in trials::schedule(&SIDES) {
        let i = usize::from(mode == SIDES[1]);
        // Keep the first control for every timed read. All other files
        // live in private temporary folders only until the cross-check.
        let scratch = tempfile::tempdir_in(root)?;
        let path = if round == 0 && i == 0 {
            model.clone()
        } else {
            fixture.path(scratch.path())
        };
        let mut sample =
            Sample::measure(fixture.command(bins[i], &path).arg("--save"), round, mode)?;
        sample.result["cross_read"] = invoke(&mut fixture.command(bins[1 - i], &path))?;
        saves.push(sample);
    }
    let model_file_sha256 = digest(&model)?;
    let mut reads = vec![];
    for (round, mode) in trials::schedule(&READERS) {
        let cmd = if mode == READERS[2] {
            let mut cmd = Command::new(cli);
            cmd.args(["text", "inspect"]).arg(&model);
            cmd
        } else {
            fixture.command(bins[usize::from(mode == SIDES[1])], &model)
        };
        reads.push(Sample::measure(&cmd, round, mode)?);
    }
    Ok(Case {
        fixture,
        model_file_sha256,
        saves,
        reads,
    })
}

fn collect(previous: &Path, root: &Path) -> Result<Study> {
    let previous = previous.canonicalize()?;
    let previous_sha256 = digest(&previous)?;
    let cli = artifact(
        "tabrivet",
        &["--release", "--no-default-features", "--example", "bundle"],
    )?;
    let current = cli
        .parent()
        .context("missing release directory")?
        .join(format!("examples/bundle{EXE_SUFFIX}"));
    let current_sha256 = digest(&current)?;
    let cli_sha256 = digest(&cli)?;
    ensure!(
        previous_sha256 != current_sha256 && digest(&previous)? == previous_sha256,
        "provide a separate copy of the previous release worker"
    );
    let cases = CASES
        .into_iter()
        .map(|case| measure(case, root, [&previous, &current], &cli))
        .collect::<Result<_>>()?;
    ensure!(
        previous_sha256 == digest(&previous)?
            && current_sha256 == digest(&current)?
            && cli_sha256 == digest(&cli)?,
        "worker changed during collection"
    );
    Ok(Study {
        previous_sha256,
        current_sha256,
        cli_sha256,
        cases,
    })
}

pub(super) fn summaries(dir: &Path, published: bool) -> Result<Vec<Summary>> {
    let path = dir.join(FILE);
    if published {
        ensure!(digest(&path)? == AUDITED, "changed sparse bundle archive");
    }
    let study: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(
        study.cases.len() == CASES.len()
            && valid_hash(&study.previous_sha256)
            && valid_hash(&study.current_sha256)
            && valid_hash(&study.cli_sha256)
            && !study
                .previous_sha256
                .eq_ignore_ascii_case(&study.current_sha256)
            && !study
                .cli_sha256
                .eq_ignore_ascii_case(&study.previous_sha256)
            && !study.cli_sha256.eq_ignore_ascii_case(&study.current_sha256),
        "invalid worker or case count"
    );
    study
        .cases
        .iter()
        .zip(CASES)
        .map(|(case, expected)| {
            ensure!(case.fixture == expected, "changed bundle fixture");
            case.verify((!published).then_some(dir))
                .with_context(|| expected.label())
        })
        .collect()
}

pub fn run(args: Args) -> Result<()> {
    let dir = if let Some(dir) = args.archive {
        dir
    } else {
        let dir = output_dir("bundles.")?;
        println!("Saving verified files and timings to {}", dir.display());
        let study = collect(&args.previous.context("missing --previous")?, &dir)?;
        save(&dir.join(FILE), &serde_json::to_value(study)?)?;
        dir
    };
    println!("Six rounds after warm-ups · operation time, wall time and peak RSS ↓");
    for s in summaries(&dir, dir == Path::new(RESULTS))? {
        println!("{} · {} bytes", s.name, s.bytes);
        s.save.print("save");
        s.load.print("load");
        let m = s.inspect.current;
        println!(
            "  text inspect: {:.3} ms · wall {:.2} ms · peak {} MiB",
            m.operation_ms,
            m.wall_ms,
            trials::format_mib(m.peak_mib)
        );
    }
    println!("Verified {}", dir.join(FILE).display());
    Ok(())
}
