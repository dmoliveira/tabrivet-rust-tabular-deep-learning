use super::{
    Allocation, Experiment, FILE, FORMATS, MODES, PLAN, PROTOCOL, Plan, Study, Workload, calls,
    digest, uniform_prefixes,
};
use crate::{artifact, compare::invoke, install::sha256, output_dir};
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};

pub(super) fn check_inputs(dir: &Path, p: &Plan) -> Result<String> {
    check_width(dir, p, p.dataset.width())
}

pub(super) fn check_width(dir: &Path, p: &Plan, width: usize) -> Result<String> {
    check_prefix(dir, p, width)?;
    // SafeTensors metadata can change order. Require the same file within
    // this run and the original content digest in every worker.
    digest(&dir.join("uniform-42/best.safetensors"))
}

pub(super) fn check_prefix(dir: &Path, p: &Plan, width: usize) -> Result<()> {
    let groups = File::open(dir.join("prefix.groups"))?;
    let matrix = File::open(dir.join("prefix.f32"))?;
    ensure!(
        groups.metadata()?.len() == (4 * p.queries) as u64
            && matrix.metadata()?.len() == (4 * p.candidates * width) as u64
            && sha256(groups.chain(matrix))? == p.prefix_sha256
            && digest(&dir.join("validation.csv"))? == p.validation_sha256,
        "validation rows or fitted prefix changed"
    );
    Ok(())
}

pub(super) fn workload(
    plan: &Plan,
    format: &str,
    command: impl Fn(&Path) -> Command,
    worker: &Path,
    counter: &Path,
    check: impl FnOnce(&Allocation) -> Result<()>,
) -> Result<Workload> {
    println!("{} · {format}", plan.dataset.title());
    let allocations: Allocation = serde_json::from_value(invoke(&mut command(counter))?)?;
    check(&allocations)?;
    let [throughput, latency] = calls::measure(
        |_| command(worker),
        &MODES,
        MODES,
        plan.passes,
        &plan.output(format),
    )?;
    Ok(Workload {
        format: format.into(),
        allocations,
        throughput,
        latency,
    })
}

fn experiment(root: &Path, plan: Plan, worker: &Path, counter: &Path) -> Result<Experiment> {
    let dir = root.join(plan.dataset.key());
    let model_file_sha256 = check_inputs(&dir, &plan)?;
    let mut workloads = Vec::new();
    for format in FORMATS {
        let command = |program: &Path| {
            let mut cmd = Command::new(program);
            cmd.arg(&dir).arg(format);
            cmd
        };
        workloads.push(workload(&plan, format, command, worker, counter, |a| {
            a.check(&plan, format)
        })?);
    }
    ensure!(
        model_file_sha256 == check_inputs(&dir, &plan)?,
        "model changed"
    );
    Ok(Experiment {
        plan,
        model_file_sha256,
        workloads,
    })
}

pub(super) fn measure(root: &Path) -> Result<PathBuf> {
    let protocol_sha256 = digest(Path::new(PROTOCOL))?;
    ensure!(protocol_sha256 == PLAN, "changed measurement protocol");
    let prefixes = uniform_prefixes()?;
    let flags = ["--release", "--no-default-features"];
    let worker = artifact("rank_calls", &flags)?;
    let counter = artifact("rank_alloc", &flags)?;
    let worker_sha256 = digest(&worker)?;
    let allocation_worker_sha256 = digest(&counter)?;
    let dir = output_dir("rank-session.")?;
    println!("Saving measurements to {}", dir.display());
    let mut experiments = vec![];
    for prefix in prefixes {
        let title = prefix.dataset.title();
        experiments.push(experiment(root, Plan::new(prefix), &worker, &counter).context(title)?);
    }
    ensure!(worker_sha256 == digest(&worker)? && allocation_worker_sha256 == digest(&counter)?);
    let study = Study {
        version: 1,
        protocol_sha256,
        worker_sha256,
        allocation_worker_sha256,
        experiments,
    };
    calls::builds::save(&dir.join(FILE), &study)?;
    Ok(dir)
}
