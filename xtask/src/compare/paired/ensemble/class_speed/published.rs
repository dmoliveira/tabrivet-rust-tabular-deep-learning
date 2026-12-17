//! The runner wrote the build manifests separately, before the first
//! probe. The member exports were produced only after the clocks stopped.
use super::{BUILD, FILE, Study, builds, digest, references, sha256};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, path::Path};

pub(super) fn load(dir: &Path) -> Result<(Study, Value)> {
    let receipt = dir.join("class-speed/build.json");
    ensure!(digest(&receipt)? == BUILD, "changed class-speed build");
    let build = crate::compare::read_json(&receipt)?;
    let pin = build["files"][FILE]
        .as_str()
        .context("missing archive digest")?;
    let study = builds::read_bounded(dir, FILE, pin, 256 << 20)?;
    Ok((study, build))
}

fn check_fits(study: &Study, report: &Value, text: &str) -> Result<()> {
    let check = |path: String, hash: &str| -> Result<()> {
        let line = format!("{hash}  runs/classes/{path}");
        ensure!(text.lines().any(|l| l == line), "unmatched {path}");
        Ok(())
    };
    for (dataset, seed, hash) in study.lock.fits.independent_files() {
        check(
            format!("{dataset}/trial-001/seed-{seed}/best.safetensors"),
            hash,
        )?;
    }
    let models = report["fixtures"]["models"]
        .as_array()
        .context("missing models")?;
    for (dataset, model) in study.lock.fits.scaled.classifier_files() {
        let sidecar = models
            .iter()
            .find(|m| m["dataset"] == dataset && m["mode"] == "scaled")
            .and_then(|m| m["sidecar_sha256"].as_str())
            .context("missing temperature")?;
        let base = format!("scaled/42/{dataset}/shared");
        check(format!("{base}/best.safetensors"), model)?;
        check(format!("{base}/temperature.json"), sidecar)?;
    }
    Ok(())
}

pub(super) fn check(dir: &Path, build: &Value, study: &Study, report: &Value) -> Result<()> {
    let base = dir.join("class-speed");
    for file in [
        "host.txt",
        "sources.txt",
        "common.sha256",
        "workers.sha256",
        "inputs.sha256",
        "members.sha256",
        "members.json.gz",
    ] {
        ensure!(
            build["files"][file] == digest(&base.join(file))?,
            "changed class-speed/{file}"
        );
    }
    let lock = &study.lock;
    let workers = format!(
        "{}  target/release/tabrivet\n{}  target/release/examples/class_calls\n",
        lock.fits.scaled.cli_sha256, lock.worker_sha256
    );
    ensure!(
        fs::read_to_string(base.join("workers.sha256"))? == workers
            && fs::read_to_string(base.join("sources.txt"))?
                == format!(
                    "src {}\n",
                    lock.plan["library_tree"].as_str().context("library tree")?
                )
            && build["binding"] == study.binding,
        "unexpected timing worker, trainer or verification lock"
    );
    check_fits(
        study,
        report,
        &fs::read_to_string(base.join("inputs.sha256"))?,
    )?;

    references::check_members(&base, &lock.fits, &lock.references)?;
    let record = lock.record(&report["fixtures"], &study.binding);
    let verification = serde_json::to_vec_pretty(&record)?;
    let mut replay = serde_json::to_vec_pretty(report)?;
    replay.push(b'\n');
    ensure!(
        build["verification_sha256"] == sha256(&verification[..])?
            && build["report_sha256"] == sha256(&replay[..])?,
        "hosted verification or timing report changed"
    );
    Ok(())
}
