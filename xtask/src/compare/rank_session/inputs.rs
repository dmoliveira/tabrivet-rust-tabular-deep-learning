//! Compare the same CPU ranking session before and after compact input scratch.
use super::{
    Allocation, Dataset, Plan, RESULTS, calls, collect, digest, uniform_prefixes, valid_hash,
};
use crate::{
    compare::{document, invoke, paired::ranking::keys, save, trials::SIDES},
    output_dir,
};
use anyhow::{Context, Result, ensure};
use calls::builds::{self, Decision, Workers, Workload};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const PROTOCOL: &str = "benchmarks/rank-inputs-protocol.md";
const PLAN: &str = "22325af000afa2ac2e7493fc8ff8f01c80627fa89eb3b081aebff60f4eadf1c8";
const FIXTURES: &str = "rank-inputs-fixtures.json";
const REFERENCE: &str = "6dba924a3bf8004e6637592701ceb38fc5d24425aa51cf2b6d78f263519d9440";
const FILE: &str = "native-rank-inputs.json.gz";
const AUDITED: &str = "895baa869889ebeb070ced412ac4eca78dee63d0492718a238de328874b27124";
const FORMATS: [&str; 2] = ["rows", "csr"];

#[derive(clap::Args)]
pub struct Args {
    /// Prepare Base and Key fixtures from an existing rank-weighting run.
    #[arg(long, conflicts_with_all = ["fixtures", "previous", "archive"])]
    prepare: Option<PathBuf>,
    /// Directory produced by --prepare.
    #[arg(long, required_unless_present_any = ["prepare", "archive"], requires = "previous")]
    fixtures: Option<PathBuf>,
    /// Previous build's rank_calls and rank_alloc release workers.
    #[arg(long, requires = "fixtures")]
    previous: Option<PathBuf>,
    /// Replay the published study or a local measurement directory.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with_all=["fixtures","previous"])]
    archive: Option<PathBuf>,
    /// Print all paired metrics, allocation counts and the decision as JSON.
    #[arg(long, requires = "archive", conflicts_with_all = ["prepare", "fixtures", "previous"])]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    base: Plan,
    key: Plan,
    selection: keys::Selection,
}

fn prepare(ranking: &Path) -> Result<()> {
    let root = output_dir("rank-fixtures.")?;
    println!("Preparing ranking inputs in {}", root.display());
    let mut fixtures = vec![];
    for base in uniform_prefixes()? {
        let dataset = base.dataset;
        let source = ranking.join(dataset.key());
        let dir = root.join("base").join(dataset.key());
        fs::create_dir_all(dir.join("uniform-42"))?;
        for name in [
            "validation.csv",
            "prefix.groups",
            "prefix.f32",
            "uniform-42/best.safetensors",
        ] {
            fs::copy(source.join(name), dir.join(name))?;
        }
        println!("{} · fitting Key", dataset.title());
        let (key, selection) = keys::fit(&source, &root.join("key"), &base)?;
        let base = Plan::new(base);
        collect::check_inputs(&dir, &base)?;
        fixtures.push(Fixture {
            base,
            key: Plan::new(key),
            selection,
        });
    }
    let path = root.join(FIXTURES);
    save(&path, &serde_json::to_value(fixtures)?)?;
    ensure!(
        digest(&path)? == REFERENCE,
        "different ranking fits or inputs; see {}",
        path.display()
    );
    println!("Verified {} · {REFERENCE}", path.display());
    Ok(())
}

struct Case {
    design: &'static str,
    plan: Plan,
    width: usize,
}

fn cases(root: &Path) -> Result<Vec<Case>> {
    let path = root.join(FIXTURES);
    ensure!(
        digest(Path::new(PROTOCOL))? == PLAN && digest(&path)? == REFERENCE,
        "changed ranking inputs protocol or fixtures"
    );
    let fixtures: [Fixture; 3] = document(path)?;
    Ok(fixtures
        .into_iter()
        .flat_map(|f| {
            [
                Case {
                    design: "base",
                    width: f.base.dataset.width(),
                    plan: f.base,
                },
                Case {
                    design: "key",
                    width: f.key.dataset.keyed_width(),
                    plan: f.key,
                },
            ]
        })
        .collect())
}

impl Case {
    fn check(&self, probes: &[Allocation; 2], format: &str) -> Result<[usize; 2]> {
        let [before, after] = probes;
        let numeric = self.plan.numeric_width();
        before.check_widths(&self.plan, format, &[self.width])?;
        after.check_widths(&self.plan, format, &[numeric])?;
        ensure!(
            before.buffer_bytes == after.buffer_bytes + 4 * (self.width - numeric)
                && before.batch == after.batch,
            "changed heap usage or unexpected retained capacity"
        );
        Ok([before.buffer_bytes, after.buffer_bytes])
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Experiment {
    model_file_sha256: String,
    workloads: [Workload<Allocation>; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    protocol_sha256: String,
    fixtures_sha256: String,
    workers: Workers<String>,
    experiments: Vec<Experiment>,
}

fn measure(root: &Path, previous: &Path) -> Result<PathBuf> {
    let cases = cases(root)?;
    let (programs, workers) = Workers::prepare(previous, ["rank_calls", "rank_alloc"])?;
    let dir = output_dir("rank-inputs.")?;
    println!("Saving measurements to {}", dir.display());
    let mut experiments = vec![];
    for case in cases {
        let p = &case.plan;
        let data = root.join(case.design).join(p.dataset.key());
        let model = collect::check_width(&data, p, case.width)?;
        let run = |format: &str| -> Result<Workload<Allocation>> {
            println!("{} · {} · {format}", p.dataset.title(), case.design);
            let command = |path: &Path| {
                let mut cmd = Command::new(path);
                cmd.arg(&data).arg(format);
                cmd
            };
            let probe = |path: &Path| -> Result<Allocation> {
                Ok(serde_json::from_value(invoke(&mut command(path))?)?)
            };
            let probes = [probe(&programs.alloc[0])?, probe(&programs.alloc[1])?];
            case.check(&probes, format)?;
            let output = p.output(format);
            let clocks = calls::measure(
                |i| command(&programs.calls[i]),
                &SIDES,
                ["session"; 2],
                p.passes,
                &output,
            )?;
            Workload::new(probes, clocks, &workers, &model, &output)
        };
        let workloads = [run(FORMATS[0])?, run(FORMATS[1])?];
        ensure!(
            collect::check_width(&data, p, case.width)? == model,
            "model changed"
        );
        experiments.push(Experiment {
            model_file_sha256: model,
            workloads,
        });
    }
    ensure!(programs.hashes()? == workers, "workers changed");
    builds::save(
        &dir.join(FILE),
        &Study {
            protocol_sha256: PLAN.into(),
            fixtures_sha256: REFERENCE.into(),
            workers,
            experiments,
        },
    )?;
    Ok(dir)
}

pub(in crate::compare) struct Row {
    pub dataset: Dataset,
    pub design: &'static str,
    pub format: &'static str,
    pub width: usize,
    pub buffers: [usize; 2],
    pub stats: calls::Summary,
    queries: usize,
    candidates: usize,
    heap: [calls::Events; 2],
    batch: calls::Events,
}

impl Row {
    pub fn primary(&self) -> bool {
        self.dataset == Dataset::Msweb && self.design == "key" && self.format == "rows"
    }

    pub fn control(&self) -> bool {
        self.format == "csr" || (self.design == "base" && self.dataset != Dataset::Restaurants)
    }

    fn report(&self) -> serde_json::Value {
        let mut metrics = self.stats.report("queries_per_second", 5);
        metrics["session_buffer_bytes"] = json!(self.buffers);
        json!({
            "dataset":self.dataset, "design":self.design, "format":self.format,
            "width": self.width, "primary": self.primary(), "control": self.control(),
            "calls_per_probe": self.queries, "candidates_per_pass": self.candidates,
            "heap":self.heap, "batch_control":self.batch, "metrics":metrics,
        })
    }
}

pub(in crate::compare) fn summaries(dir: &Path) -> Result<Vec<Row>> {
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    study.workers.check()?;
    let cases = cases(Path::new(RESULTS))?;
    ensure!(
        study.protocol_sha256 == PLAN
            && study.fixtures_sha256 == REFERENCE
            && study.experiments.len() == cases.len(),
        "wrong ranking inputs study"
    );
    let mut rows = vec![];
    let mut layout = None;
    for (ex, case) in study.experiments.into_iter().zip(cases) {
        let p = &case.plan;
        ensure!(valid_hash(&ex.model_file_sha256), "invalid model digest");
        for (w, format) in ex.workloads.into_iter().zip(FORMATS) {
            let buffers = case.check(&w.probes, format)?;
            let overhead = buffers[0] - 4 * case.width;
            ensure!(
                layout.replace(overhead).is_none_or(|n| n == overhead),
                "changed session layout"
            );
            let heap = w.probes.each_ref().map(|a| a.session);
            let batch = w.probes[0].batch;
            let stats = w
                .analyze(
                    &study.workers,
                    &ex.model_file_sha256,
                    &p.output(format),
                    p.queries * p.passes,
                    buffers.map(Some),
                )
                .with_context(|| format!("{} · {} · {format}", p.dataset.title(), case.design))?;
            rows.push(Row {
                dataset: p.dataset,
                design: case.design,
                format,
                width: case.width,
                buffers,
                stats,
                queries: p.queries,
                candidates: p.candidates,
                heap,
                batch,
            });
        }
    }
    Ok(rows)
}

pub(in crate::compare) fn decision(rows: &[Row]) -> Decision {
    Decision::assess(
        3,
        rows.iter()
            .filter(|r| !r.control())
            .map(|r| (r.primary(), &r.stats)),
    )
}

pub fn run(args: Args) -> Result<()> {
    if let Some(root) = args.prepare {
        cases(Path::new(RESULTS))?;
        return prepare(&root);
    }
    let dir = match args.archive {
        Some(dir) => dir,
        None => measure(
            &args.fixtures.context("missing --fixtures")?,
            &args.previous.context("missing --previous")?,
        )?,
    };
    let rows = summaries(&dir)?;
    if args.json {
        return calls::print_json(
            "rank-inputs",
            PLAN,
            SIDES,
            Some(decision(&rows)),
            rows.iter().map(Row::report),
        );
    }
    println!("Previous → current · six pairs · time and RAM ↓ · queries/s ↑");
    for r in &rows {
        println!(
            "{} · {} · {} · {}",
            r.dataset.title(),
            r.design,
            r.format,
            builds::role(&r.stats, r.primary(), r.control())
        );
        r.stats.print(SIDES, "query", "queries");
        let [a, b] = r.buffers;
        println!("  {a} → {b} retained bytes · zero warmed session heap events");
        r.stats.print_resolution();
    }
    decision(&rows).print();
    Ok(())
}
