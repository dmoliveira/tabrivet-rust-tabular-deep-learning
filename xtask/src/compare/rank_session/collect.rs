use super::{
    Allocation, Experiment, FILE, FORMATS, MODES, PLAN, PROTOCOL, Plan, Study, Workload, calls,
    digest, uniform_prefixes,
};
use crate::{artifact, compare::invoke, install::sha256, output_dir};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde_json::json;
use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
    process::Command,
};

pub(super) fn check_inputs(dir: &Path, p: &Plan) -> Result<String> {
    let groups = File::open(dir.join("prefix.groups"))?;
    let matrix = File::open(dir.join("prefix.f32"))?;
    ensure!(
        groups.metadata()?.len() == (4 * p.queries) as u64
            && matrix.metadata()?.len() == (4 * p.candidates * p.dataset.width()) as u64
            && sha256(groups.chain(matrix))? == p.prefix_sha256
            && digest(&dir.join("validation.csv"))? == p.validation_sha256,
        "validation rows or fitted prefix changed"
    );
    // SafeTensors metadata can change order. Require the same file within
    // this run and the original content digest in every worker.
    digest(&dir.join("uniform-42/best.safetensors"))
}

fn experiment(root: &Path, plan: Plan, worker: &Path, counter: &Path) -> Result<Experiment> {
    let dir = root.join(plan.dataset.key());
    let model_file_sha256 = check_inputs(&dir, &plan)?;
    let mut workloads = Vec::new();
    for format in FORMATS {
        println!("{} · {format}", plan.dataset.title());
        let command = |program: &Path| {
            let mut cmd = Command::new(program);
            cmd.arg(&dir).arg(format);
            cmd
        };
        let allocations: Allocation = serde_json::from_value(invoke(&mut command(counter))?)?;
        allocations.check(&plan, format)?;
        let output = json!({"content_sha256": plan.content_sha256, "format":format,
            "top_sha256": plan.top_sha256});
        let [throughput, latency] =
            calls::measure(|_| command(worker), &MODES, MODES, plan.passes, &output)?;
        workloads.push(Workload {
            format: format.into(),
            allocations,
            throughput,
            latency,
        });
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
    save(&dir.join(FILE), &study)?;
    Ok(dir)
}

pub(super) fn save(path: &Path, study: &impl serde::Serialize) -> Result<()> {
    let file = BufWriter::new(File::create_new(path)?);
    let mut archive = GzEncoder::new(file, Compression::default());
    serde_json::to_writer(&mut archive, study)?;
    archive.finish()?.flush()?;
    Ok(())
}
