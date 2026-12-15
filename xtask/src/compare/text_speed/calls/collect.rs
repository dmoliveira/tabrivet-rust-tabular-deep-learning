use super::{
    Args, Case, FILE, MODES, PLAN, PROTOCOL, Sample, Study, Trial, Workload, passes, workloads,
};
use crate::{
    artifact,
    compare::{digest, invoke, trials, valid_hash},
    output_dir,
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use std::{
    fs::File,
    path::{Path, PathBuf},
    process::Command,
};

fn measure_case(
    args: &Args,
    worker: &Path,
    counter: &Path,
    method: &str,
    case: Case,
) -> Result<Workload> {
    let (model, input, text) = case.validation_paths(
        method,
        args.sentiment.as_deref().context("missing --sentiment")?,
        args.topics.as_deref().context("missing --topics")?,
    );
    let model_file_sha256 = digest(&model)?;
    ensure!(
        digest(&input)? == case.input_sha256,
        "different validation CSV"
    );
    let command = |program: &Path| {
        let mut cmd = Command::new(program);
        cmd.arg(&model).arg(&input).arg(text);
        cmd
    };
    let csr = invoke(command(worker).args(["csr", "1"]))?;
    let output = &csr["output"];
    ensure!(
        csr["active"] == case.active_entries
            && output["rows"] == case.rows
            && output["features"] == case.features
            && output["labels"] == serde_json::to_value(case.labels())?
            && output["content_sha256"] == case.content_sha256
            && output["probabilities_sha256"] == case.probabilities_sha256,
        "CSR differs from the frozen validation export"
    );
    let bits_sha256 = output["bits_sha256"]
        .as_str()
        .context("missing probability bits")?
        .to_owned();
    ensure!(valid_hash(&bits_sha256));
    let allocations = serde_json::from_value(invoke(&mut command(counter))?)?;
    let passes = passes(&case);
    let measure = |histogram: bool| -> Result<Vec<Sample>> {
        let mut samples = vec![];
        for (round, mode) in trials::schedule(&MODES) {
            let mut cmd = command(worker);
            cmd.arg(mode).arg(passes.to_string());
            if histogram {
                cmd.arg("--histogram");
            }
            let mut job = timed(&cmd, None, 0)?;
            ensure!(
                &job["result"]["output"] == output,
                "different probabilities or labels: {mode}, round {round}"
            );
            samples.push(Sample {
                trial: Trial::new(round, mode, &job)?,
                timing: serde_json::from_value(job["result"].take())?,
            });
        }
        Ok(samples)
    };
    let throughput = measure(false)?;
    let latency = measure(true)?;
    ensure!(
        digest(&input)? == case.input_sha256 && digest(&model)? == model_file_sha256,
        "model or input changed during timing"
    );
    Ok(Workload {
        case,
        method: method.into(),
        passes,
        model_file_sha256,
        bits_sha256,
        allocations,
        throughput,
        latency,
    })
}

pub(super) fn measure(args: &Args) -> Result<PathBuf> {
    let protocol_sha256 = digest(Path::new(PROTOCOL))?;
    ensure!(protocol_sha256 == PLAN, "changed measurement protocol");
    let flags = ["--release", "--no-default-features"];
    let worker = artifact("text_calls", &flags)?;
    let counter = artifact("text_alloc", &flags)?;
    let worker_sha256 = digest(&worker)?;
    let allocation_worker_sha256 = digest(&counter)?;
    let dir = output_dir("text-calls.")?;
    println!("Saving measurements to {}", dir.display());
    let mut data = Vec::new();
    for (method, case) in workloads()? {
        let name = format!("{} · {method} · {} rows", case.name, case.rows);
        println!("{name}");
        data.push(measure_case(args, &worker, &counter, method, case).with_context(|| name)?);
    }
    ensure!(worker_sha256 == digest(&worker)? && allocation_worker_sha256 == digest(&counter)?);
    let study = Study {
        protocol_sha256,
        worker_sha256,
        allocation_worker_sha256,
        workloads: data,
    };
    let mut archive = GzEncoder::new(File::create_new(dir.join(FILE))?, Compression::default());
    serde_json::to_writer(&mut archive, &study)?;
    archive.finish()?;
    Ok(dir)
}
