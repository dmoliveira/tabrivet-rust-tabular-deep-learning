//! Hold the request API fixed, switching only the scoring executable.
use super::{
    Allocation, Dataset, FORMATS, MODES, Plan, RESULTS, Sample, calls, collect, criteria, digest,
    print_queries, print_resolution, read, uniform_prefixes, valid_hash,
};
use crate::{
    artifact,
    compare::{invoke, trials::SIDES},
    output_dir,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeSet,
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

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Workers<T> {
    calls: [T; 2],
    alloc: [T; 2],
}

impl Workers<String> {
    fn check(&self) -> Result<()> {
        let hashes: BTreeSet<_> = self
            .calls
            .iter()
            .chain(&self.alloc)
            .map(|h| h.to_ascii_lowercase())
            .collect();
        ensure!(
            hashes.len() == 4 && hashes.iter().all(|hash| valid_hash(hash)),
            "expected four distinct worker digests"
        );
        Ok(())
    }
}

impl Workers<PathBuf> {
    fn hashes(&self) -> Result<Workers<String>> {
        let pair = |p: &[PathBuf; 2]| -> Result<_> { Ok([digest(&p[0])?, digest(&p[1])?]) };
        Ok(Workers {
            calls: pair(&self.calls)?,
            alloc: pair(&self.alloc)?,
        })
    }

    fn measure(&self, root: &Path, plan: Plan) -> Result<Experiment> {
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
            let allocations = [probe(&self.alloc[0])?, probe(&self.alloc[1])?];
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
                    |side| command(&self.calls[side]),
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
    let old = |name: &str| {
        previous
            .join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
            .canonicalize()
    };
    let (calls, alloc) = (old("rank_calls")?, old("rank_alloc")?);
    let before = [digest(&calls)?, digest(&alloc)?];
    let flags = ["--release", "--no-default-features"];
    let programs = Workers {
        calls: [calls, artifact("rank_calls", &flags)?],
        alloc: [alloc, artifact("rank_alloc", &flags)?],
    };
    let workers = programs.hashes()?;
    workers.check()?;
    ensure!(
        [&workers.calls[0], &workers.alloc[0]] == before.each_ref(),
        "previous build overwritten"
    );
    let dir = output_dir("rank-projection.")?;
    println!("Saving measurements to {}", dir.display());
    let experiments = plans
        .map(|p| programs.measure(root, p))
        .collect::<Result<_>>()?;
    ensure!(
        programs.hashes()? == workers,
        "workers changed during timing"
    );
    collect::save(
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
                    stats,
                });
            }
        }
    }
    Ok(rows)
}

pub(in crate::compare) struct Decision {
    pub primary: bool,
    pub improved: usize,
    pub regressions: usize,
    pub peak_misses: usize,
    pub tail_misses: usize,
}

impl Decision {
    pub fn from(rows: &[Row]) -> Self {
        let mut d = Self {
            primary: false,
            improved: 0,
            regressions: 0,
            peak_misses: 0,
            tail_misses: 0,
        };
        for row in rows.iter().filter(|r| !r.control()) {
            let c = criteria(&row.stats.rounds, 5);
            if row.primary() {
                d.primary = c.met();
            }
            d.improved += usize::from(c.faster);
            d.regressions += usize::from(c.regression);
            d.peak_misses += usize::from(!c.peak_ok);
            d.tail_misses += usize::from(!c.tail_ok);
        }
        d
    }

    pub fn adopt(&self) -> bool {
        self.primary && self.improved >= 15 && self.regressions == 0 && self.peak_misses == 0
    }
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
    println!("Previous → current · six pairs · time and RAM ↓ · queries/s ↑");
    for r in &rows {
        let c = criteria(&r.stats.rounds, 5);
        let role = if r.primary() {
            "primary"
        } else if r.control() {
            "control"
        } else {
            "replication"
        };
        println!(
            "{} · {} · {} · {role}{}{}{}",
            r.dataset.title(),
            r.format,
            r.api,
            if c.regression { " · warm > +2%" } else { "" },
            if !c.tail_ok { " · p99 > +5%" } else { "" },
            if !c.peak_ok {
                " · peak unavailable or > +1 MiB"
            } else {
                ""
            },
        );
        print_queries(&r.stats, SIDES);
        super::print_startup(&r.stats);
        print_resolution(&r.stats);
    }
    let d = Decision::from(&rows);
    println!(
        "Projected workloads: {}/18 improved · {} warm regressions · {} p99 flags · {} peak misses · primary {} · {}",
        d.improved,
        d.regressions,
        d.tail_misses,
        d.peak_misses,
        if d.primary { "passed" } else { "missed" },
        if d.adopt() { "adopt" } else { "keep previous" }
    );
    Ok(())
}
