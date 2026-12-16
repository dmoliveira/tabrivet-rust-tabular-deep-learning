//! Compare the same external ranker scores in two inference builds.
//! No training, inference or fixture creation inside the scoring timer.
mod inputs;

use super::{RESULTS, digest, document, map, valid_hash};
use crate::{
    artifact,
    compare::{
        save,
        trials::{self, Metric, SIDES, Trial},
    },
    install::sha256,
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use inputs::{Workload, workloads};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    env::consts::EXE_SUFFIX,
    path::{Path, PathBuf},
};

const PLAN: &str = "b0eaed0a9e8f40ddaaf0a832ae6e4dae8deb9f120993f72d925e6d39b85ff072";
const FILE: &str = "native-rank-ids.json";
const AUDITED: &str = "6672f9edb3d744fc233fab7f889e8f8032f92443412f696272b35ad8569bb5d5";

#[derive(clap::Args)]
pub struct Args {
    /// Original full rank-weighting directory with seed 42's CSV exports.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    ranking: Option<PathBuf>,
    /// Folder with both control binaries: tabrivet and rank_scores.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Check archived observations without compiling either worker.
    #[arg(long,num_args=0..=1,default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Print all timings, original scores and paired comparisons.
    #[arg(long,requires="archive",conflicts_with_all=["ranking","previous"])]
    json: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Layout {
    Separate,
    Combined,
    Sdk,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    dataset: String,
    layout: Layout,
    passes: usize,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Programs<T> {
    cli: [T; 2],
    sdk: [T; 2],
}

impl<T> Programs<T> {
    fn for_layout(&self, layout: Layout) -> &[T; 2] {
        if layout == Layout::Sdk {
            &self.sdk
        } else {
            &self.cli
        }
    }
}

impl Programs<PathBuf> {
    fn build(previous: &Path) -> Result<Self> {
        let pair = |name: &str| -> Result<_> {
            let a = previous
                .join(format!("{name}{EXE_SUFFIX}"))
                .canonicalize()?;
            let before = digest(&a)?;
            let b = artifact(name, &["--profile", "inference", "--no-default-features"])?;
            ensure!(before == digest(&a)?, "overwritten control");
            Ok([a, b])
        };
        Ok(Self {
            cli: pair("tabrivet")?,
            sdk: pair("rank_scores")?,
        })
    }

    fn hashes(&self) -> Result<Programs<String>> {
        let pair = |p: &[PathBuf; 2]| -> Result<_> { Ok([digest(&p[0])?, digest(&p[1])?]) };
        Ok(Programs {
            cli: pair(&self.cli)?,
            sdk: pair(&self.sdk)?,
        })
    }
}

impl Programs<String> {
    fn check(&self) -> Result<()> {
        let unique: BTreeSet<_> = self
            .cli
            .iter()
            .chain(&self.sdk)
            .map(|h| h.to_ascii_lowercase())
            .collect();
        ensure!(
            unique.len() == 4 && unique.iter().all(|h| valid_hash(h)),
            "expected four distinct binaries"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    trial: Trial,
    operation_seconds: f64,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_before_json_bytes: Option<u64>,
    binary_sha256: String,
    report_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    request: Request,
    observations: Vec<Observation>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    map_sha256: String,
    binaries: Programs<String>,
    batches: Vec<Batch>,
}

fn hash(report: &Value) -> Result<String> {
    sha256(serde_json::to_vec(report)?.as_slice())
}

fn measure(previous: &Path, ranking: &Path) -> Result<PathBuf> {
    let dir = crate::output_dir("rank-ids.")?;
    println!("Saving ranking ID comparison in {}", dir.display());
    let programs = Programs::build(previous)?;
    let binaries = programs.hashes()?;
    binaries.check()?;
    let mut batches = vec![];
    for job in workloads(Some((ranking, &dir)))? {
        let layout = job.request.layout;
        let mut observations = Vec::new();
        for (round, mode) in trials::schedule(&SIDES) {
            let index = usize::from(mode == SIDES[1]);
            let cmd = job.command(&programs.for_layout(layout)[index]);
            let mut response = timed(&cmd, None, 0)?;
            // On other platforms the supervisor has only the worker's
            // pre-JSON peak. It is not an observation through process exit.
            if !cfg!(any(target_os = "linux", target_os = "macos")) {
                response["peak_rss_bytes"] = Value::Null;
            }
            let trial = Trial::new(round, mode, &response)?;
            let mut report = response["result"].take();
            let obj = report.as_object_mut().context("worker report")?;
            let seconds = obj
                .remove("elapsed_seconds")
                .and_then(|x| x.as_f64())
                .context("operation time")?;
            let peak: Option<u64> =
                serde_json::from_value(obj.remove("peak_rss_bytes").context("worker peak")?)?;
            let rounded = peak.map(|b| (b as f64 * 100. / 1_048_576.).round_ties_even() / 100.);
            ensure!(
                obj.remove("peak_rss_mib") == Some(json!(rounded)),
                "inconsistent RAM units"
            );
            ensure!(
                report == job.expected,
                "changed scores or inputs: {:?} {mode}",
                job.request
            );
            observations.push(Observation {
                trial,
                operation_seconds: seconds,
                peak_before_json_bytes: peak,
                binary_sha256: binaries.for_layout(layout)[index].clone(),
                report_sha256: hash(&report)?,
            });
        }
        batches.push(Batch {
            request: job.request,
            observations,
        });
    }
    ensure!(
        programs.hashes()? == binaries,
        "worker changed during measurement"
    );
    let archive = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        map_sha256: map::AUDITED.into(),
        binaries,
        batches,
    };
    save(&dir.join(FILE), &serde_json::to_value(archive)?)?;
    Ok(dir)
}

fn slower(m: &Metric) -> bool {
    m.paired_delta > 0.5 && m.paired_delta > 0.05 * m.previous
}

fn faster(m: &Metric) -> bool {
    m.paired_delta < 0. && m.wins >= 4
}

impl Batch {
    fn summarize(&self, job: &Workload, binaries: &Programs<String>) -> Result<Value> {
        ensure!(self.request == job.request, "unexpected workload");
        let expected = hash(&job.expected)?;
        let obs = &self.observations;
        let runs: Vec<_> = obs.iter().map(|o| o.trial.clone()).collect();
        trials::check_order(&runs, trials::schedule(&SIDES))?;
        let workers = binaries.for_layout(self.request.layout);
        for o in obs {
            ensure!(
                o.binary_sha256 == workers[usize::from(o.trial.mode() == SIDES[1])]
                    && o.report_sha256 == expected,
                "different program or report"
            );
            ensure!(
                o.operation_seconds > 0.
                    && o.operation_seconds <= o.trial.wall_seconds()
                    && o.peak_before_json_bytes != Some(0)
                    && o.peak_before_json_bytes
                        .zip(o.trial.peak_at_exit_bytes())
                        .is_none_or(|(p, e)| p <= e),
                "invalid timing or peak"
            );
        }
        // The schedule above establishes six complete pairs after the warm-up.
        let pairs = std::array::from_fn::<_, 6, _>(|i| {
            let [a, b] = [&obs[2 + 2 * i], &obs[3 + 2 * i]];
            if a.trial.mode() == SIDES[0] {
                [a, b]
            } else {
                [b, a]
            }
        });
        let lower =
            |read: fn(&Observation) -> f64| trials::metric(pairs.map(|p| p.map(read)), false);
        let op = lower(|o| o.operation_seconds * 1000.);
        let wall = lower(|o| o.trial.wall_seconds() * 1000.);
        let count = job.expected["rows"].as_u64().context("missing row count")?
            * self.request.passes as u64;
        let rates = trials::metric(
            pairs.map(|p| p.map(|o| count as f64 / o.operation_seconds)),
            true,
        );
        let complete = obs[2..]
            .iter()
            .all(|o| o.trial.peak_at_exit_bytes().is_some());
        let bytes = complete.then(|| lower(|o| o.trial.peak_at_exit_bytes().unwrap() as f64));
        let mib =
            complete.then(|| lower(|o| o.trial.peak_at_exit_bytes().unwrap() as f64 / 1_048_576.));
        let flagged =
            slower(&op) || slower(&wall) || mib.as_ref().is_some_and(|m| m.paired_delta > 1.);
        Ok(
            json!({"request":self.request, "report":job.expected, "rows_processed":count,
            "operation_ms":op,"wall_ms":wall,"rows_per_second":rates,
            "rows_per_second_at_median":[count as f64*1e3/op.previous,count as f64*1e3/op.current],
            "peak_bytes":bytes,"peak_mib":mib,"review":flagged,
            "operation_faster":faster(&op),"wall_faster":faster(&wall)}),
        )
    }
}

fn check_plan() -> Result<()> {
    ensure!(
        digest(Path::new("benchmarks/rank-ids-protocol.md"))? == PLAN,
        "changed rank ID protocol"
    );
    Ok(())
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Value> {
    check_plan()?;
    let path = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(digest(&path)? == AUDITED, "changed ranking ID archive");
    }
    let archive: Archive = document(path)?;
    let jobs = workloads(None)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PLAN
            && archive.map_sha256 == map::AUDITED
            && archive.batches.len() == jobs.len(),
        "changed rank ID study"
    );
    archive.binaries.check()?;
    let results = archive
        .batches
        .iter()
        .zip(&jobs)
        .map(|(b, j)| {
            b.summarize(j, &archive.binaries)
                .with_context(|| format!("{:?}", j.request))
        })
        .collect::<Result<Vec<_>>>()?;
    let primary = results[0]["wall_faster"] == true;
    let sdk = results[2]["operation_faster"] == true;
    let complete = archive
        .batches
        .iter()
        .flat_map(|b| &b.observations)
        .all(|o| o.trial.peak_at_exit_bytes().is_some());
    let review = results.iter().any(|r| r["review"] == true);
    Ok(
        json!({"archive":archive, "results":results, "primary":primary, "retail_sdk":sdk,
        "complete_peaks":complete,"review":review,"passed":primary&&sdk&&complete&&!review}),
    )
}

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(path) => path,
        None => {
            check_plan()?;
            measure(
                &args.previous.context("control")?,
                &args.ranking.context("exports")?,
            )?
        }
    };
    let report = verified(&root)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!("Control → candidate · ms ↓ · paired Δ and wins · peak MiB ↓");
    for r in report["results"].as_array().unwrap() {
        let show = |name: &str| {
            let m = &r[name];
            if m.is_null() {
                return "—".to_string();
            }
            format!(
                "{:.3} → {:.3} ({:+.3}, {}/6)",
                m["previous"].as_f64().unwrap(),
                m["current"].as_f64().unwrap(),
                m["paired_delta"].as_f64().unwrap(),
                m["wins"]
            )
        };
        let rate = &r["rows_per_second_at_median"];
        println!(
            "{} · {} ×{} · score {} · {:.0} → {:.0} rows/s ↑ · wall {} · peak {}{}",
            r["request"]["dataset"].as_str().unwrap(),
            r["request"]["layout"].as_str().unwrap(),
            r["request"]["passes"],
            show("operation_ms"),
            rate[0].as_f64().unwrap(),
            rate[1].as_f64().unwrap(),
            show("wall_ms"),
            show("peak_mib"),
            if r["review"] == true {
                " · review"
            } else {
                ""
            }
        );
    }
    println!(
        "Primary {} · Retail SDK {} · all peaks {} · review {} · passed {}",
        report["primary"],
        report["retail_sdk"],
        report["complete_peaks"],
        report["review"],
        report["passed"]
    );
    Ok(())
}
