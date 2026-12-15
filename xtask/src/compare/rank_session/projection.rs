//! Hold the request API fixed, switching only the scoring executable.
use super::{
    Allocation, Dataset, FORMATS, MODES, Plan, RESULTS, Sample, calls, collect, digest, read,
    uniform_prefixes, valid_hash,
};
use crate::{
    compare::{invoke, trials::SIDES},
    output_dir,
};
use anyhow::{Context, Result, ensure};
use calls::builds::{self, Decision, Workers};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const PROTOCOL: &str = "benchmarks/rank-projection-protocol.md";
const PLAN: &str = "928328899f6c56e103ca9f39d6924fc7bbe0e6d0b95b99e2f808a2abb4e01ea9";
const FILE: &str = "native-rank-projection.json.gz";
const AUDITED: &str = "d72f227ab3e5f080f9dd66b38a395a86d02c9d5864a23d6337414e50d210f642";

#[derive(clap::Args)]
pub struct Args {
    /// Directory with the previous rank_calls and rank_alloc release workers.
    #[arg(long, required_unless_present = "archive")]
    previous: Option<PathBuf>,
    /// The same complete rank-weighting directory as for rank-session.
    #[arg(long, required_unless_present = "archive")]
    ranking: Option<PathBuf>,
    /// Read the published results or a local measurement directory.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with_all=["previous","ranking"])]
    archive: Option<PathBuf>,
    /// Print paired measurements, heap counters and the adoption decision as JSON.
    #[arg(long, requires = "archive")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Timers {
    api: String,
    throughput: Vec<Sample>,
    latency: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    format: String,
    allocations: [Allocation; 2],
    timers: Vec<Timers>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Experiment {
    plan: Plan,
    model_file_sha256: String,
    inputs: Vec<Input>,
}

fn experiment(programs: &Workers<PathBuf>, root: &Path, plan: Plan) -> Result<Experiment> {
    let dir = root.join(plan.dataset.key());
    let model_file_sha256 = collect::check_inputs(&dir, &plan)?;
    let mut inputs = vec![];
    for format in FORMATS {
        let command = |path: &Path| {
            let mut cmd = Command::new(path);
            cmd.arg(&dir).arg(format);
            cmd
        };
        let probe = |path: &Path| -> Result<Allocation> {
            let a: Allocation = serde_json::from_value(invoke(&mut command(path))?)?;
            a.check(&plan, format)?;
            Ok(a)
        };
        let allocations = [probe(&programs.alloc[0])?, probe(&programs.alloc[1])?];
        ensure!(
            allocations[0] == allocations[1],
            "allocation or response change"
        );
        let expected = json!({"content_sha256": plan.content_sha256, "format":format,
                "top_sha256": plan.top_sha256});
        let mut timers = vec![];
        for api in MODES {
            println!("{} · {format} · {api}", plan.dataset.title());
            let [throughput, latency] = calls::measure(
                |side| command(&programs.calls[side]),
                &SIDES,
                [api; 2],
                plan.passes,
                &expected,
            )?;
            timers.push(Timers {
                api: api.into(),
                throughput,
                latency,
            });
        }
        inputs.push(Input {
            format: format.into(),
            allocations,
            timers,
        });
    }
    ensure!(
        collect::check_inputs(&dir, &plan)? == model_file_sha256,
        "model changed"
    );
    Ok(Experiment {
        plan,
        model_file_sha256,
        inputs,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    protocol_sha256: String,
    workers: Workers<String>,
    experiments: Vec<Experiment>,
}

fn measure(root: &Path, previous: &Path) -> Result<PathBuf> {
    let protocol_sha256 = digest(Path::new(PROTOCOL))?;
    ensure!(protocol_sha256 == PLAN, "changed projection protocol");
    let plans = uniform_prefixes()?.into_iter().map(Plan::new);
    let (programs, workers) = Workers::prepare(previous, ["rank_calls", "rank_alloc"])?;
    let dir = output_dir("rank-projection.")?;
    println!("Saving measurements to {}", dir.display());
    let experiments = plans
        .map(|p| experiment(&programs, root, p))
        .collect::<Result<_>>()?;
    ensure!(
        programs.hashes()? == workers,
        "workers changed during timing"
    );
    builds::save(
        &dir.join(FILE),
        &Study {
            protocol_sha256,
            workers,
            experiments,
        },
    )?;
    Ok(dir)
}

pub(in crate::compare) struct Row {
    pub dataset: Dataset,
    pub format: &'static str,
    pub api: &'static str,
    queries: usize,
    heap: [calls::Events; 2],
    pub stats: calls::Summary,
}

impl Row {
    pub fn primary(&self) -> bool {
        self.dataset == Dataset::Retail && self.format == "dense" && self.api == "session"
    }

    pub fn control(&self) -> bool {
        self.format == "embeddings"
    }
}

pub(in crate::compare) fn summaries(dir: &Path) -> Result<Vec<Row>> {
    let study: Study = read(dir, FILE, AUDITED)?;
    study.workers.check()?;
    let prefixes = uniform_prefixes()?;
    ensure!(
        study.protocol_sha256 == PLAN
            && digest(Path::new(PROTOCOL))? == PLAN
            && study.experiments.len() == prefixes.len(),
        "invalid projection study"
    );
    let mut rows = vec![];
    for (ex, prefix) in study.experiments.into_iter().zip(prefixes) {
        let plan = Plan::new(prefix);
        ensure!(
            ex.plan == plan
                && valid_hash(&ex.model_file_sha256)
                && ex.inputs.len() == FORMATS.len(),
            "changed projection inputs"
        );
        let mut retained = None;
        for (input, format) in ex.inputs.into_iter().zip(FORMATS) {
            let [a, b] = input.allocations;
            a.check(&plan, format)?;
            ensure!(
                input.format == format
                    && a == b
                    && input.timers.len() == MODES.len()
                    && retained
                        .replace(a.buffer_bytes)
                        .is_none_or(|n| n == a.buffer_bytes),
                "changed format, API count or allocations"
            );
            for (t, api) in input.timers.into_iter().zip(MODES) {
                ensure!(t.api == api, "changed API order");
                let buffers = (api == "session").then_some(a.buffer_bytes);
                let stats = calls::analyze(
                    &t.throughput,
                    &t.latency,
                    &SIDES,
                    plan.queries * plan.passes,
                    [buffers; 2],
                )
                .with_context(|| format!("{} · {format} · {api}", plan.dataset.title()))?;
                rows.push(Row {
                    dataset: plan.dataset,
                    format,
                    api,
                    queries: plan.queries,
                    heap: [&a, &b].map(|x| if api == "batch" { x.batch } else { x.session }),
                    stats,
                });
            }
        }
    }
    Ok(rows)
}

pub(in crate::compare) fn decision(rows: &[Row]) -> Decision {
    Decision::assess(
        15,
        rows.iter()
            .filter(|r| !r.control())
            .map(|r| (r.primary(), &r.stats)),
    )
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => measure(
            &args.ranking.context("missing --ranking")?,
            &args.previous.context("missing --previous")?,
        )?,
    };
    let rows = summaries(&dir)?;
    if args.json {
        return calls::print_json(
            "rank-projection",
            PLAN,
            SIDES,
            Some(decision(&rows)),
            rows.iter().map(|r| {
                json!({
                    "dataset": r.dataset, "format": r.format, "api": r.api,
                    "primary": r.primary(), "control": r.control(),
                    "calls_per_probe": r.queries, "heap": r.heap,
                    "metrics": r.stats.report("queries_per_second", 5),
                })
            }),
        );
    }
    println!("Previous → current · six pairs · time and RAM ↓ · queries/s ↑");
    for r in &rows {
        println!(
            "{} · {} · {} · {}",
            r.dataset.title(),
            r.format,
            r.api,
            builds::role(&r.stats, r.primary(), r.control())
        );
        r.stats.print(SIDES, "query", "queries");
        r.stats.print_resolution();
    }
    decision(&rows).print();
    Ok(())
}
