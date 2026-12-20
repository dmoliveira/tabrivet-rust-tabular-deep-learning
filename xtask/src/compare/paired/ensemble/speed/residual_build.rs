//! Verify the hosted projection experiment against the manifests recorded
//! before its workers ran. The report itself is derived from the raw ledgers.
use super::{Experiment, Study, builds, digest, sha256};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, path::Path};

const BUILD: &str = "60bf8f0ab30501a2ca0709af12a3966fa8f914575a6cd7d491678de36eb5e615";

pub(super) fn load(dir: &Path) -> Result<(Study, Value)> {
    let receipt = dir.join("residual-speed/build.json");
    ensure!(digest(&receipt)? == BUILD, "changed residual-speed build");
    let build = crate::compare::read_json(&receipt)?;
    let file = Experiment::Residual.file();
    let hash = build["files"][file].as_str().context("archive hash")?;
    let study = builds::read_bounded(dir, file, hash, 128 << 20)?;
    Ok((study, build))
}

pub(super) fn replay(dir: &Path) -> Result<Value> {
    let (study, build) = load(dir)?;
    let base = dir.join("residual-speed");
    for file in [
        "common.sha256",
        "workers.sha256",
        "inputs.sha256",
        "host.txt",
        "sources.txt",
        "generic-tests.txt",
        "fixed-tests.txt",
    ] {
        ensure!(
            digest(&base.join(file))? == build["files"][file],
            "changed residual-speed/{file}"
        );
    }
    let report = study.analyze(Experiment::Residual, None)?;
    let lock = &study.lock;
    let heap = lock.heap.as_ref().context("missing heap checks")?;
    let mut ids = format!("{}  target/release/tabrivet\n", lock.fits.cli_sha256);
    for (binary, hashes) in [("calls", &lock.workers), ("alloc", &heap.workers)] {
        for (side, hash) in Experiment::Residual.sides().iter().zip(hashes) {
            ids.push_str(&format!(
                "{hash}  {side}/target/release/examples/shared_{binary}\n"
            ));
        }
    }
    ensure!(
        fs::read_to_string(base.join("workers.sha256"))? == ids
            && build["binding"] == study.binding,
        "mismatched hosted binaries or verification lock"
    );
    let inputs = fs::read_to_string(base.join("inputs.sha256"))?;
    for (dataset, hash) in lock.fits.shared_files() {
        let line = format!("{hash}  runs/residual-speed/42/{dataset}/shared/best.safetensors");
        ensure!(
            inputs.lines().any(|l| l == line),
            "mismatched {dataset} fit"
        );
    }
    let record = lock.record(&report["fixtures"], &study.binding);
    let mut bytes = serde_json::to_vec_pretty(&report)?;
    bytes.push(b'\n');
    ensure!(
        sha256(&serde_json::to_vec_pretty(&record)?[..])? == build["verification_sha256"]
            && sha256(&bytes[..])? == build["report_sha256"],
        "hosted verification or residual replay changed"
    );
    Ok(report)
}
