//! A local run has the original exports. The hosted workflow additionally
//! saves a replay and an independent digest from the release executable.
use super::{SEEDS, Study, scores, serving};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{collections::BTreeSet, fs, path::Path};

pub(super) fn outputs(root: &Path, study: &Study) -> Result<()> {
    for case in &study.cases {
        let dir = case.folder(root);
        let mut expected = BTreeSet::new();
        if study.measure && case.seed == SEEDS[0] {
            for batch in serving::BATCHES {
                for round in 0..serving::FIRST.len() {
                    expected.insert(serving::log(&dir, batch, round));
                }
            }
        }
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("serve-") && name.ends_with(".jsonl") {
                ensure!(expected.remove(&entry.path()), "unexpected ledger {name}");
            }
            ensure!(
                study.include_test || !name.starts_with("test-") || !name.ends_with(".csv"),
                "unexpected held-out file {name}"
            );
        }
        ensure!(
            expected.is_empty(),
            "missing serving ledger in {}",
            dir.display()
        );
    }
    Ok(())
}

pub(super) fn hosted(root: &Path, report: &Value) -> Result<()> {
    let manifest = root.join("workers.sha256");
    let path = root.join("report.json");
    if !manifest.try_exists()? && !path.try_exists()? {
        return Ok(());
    }
    let worker = report["worker_sha256"]
        .as_str()
        .context("missing CLI digest")?;
    let line = format!("{worker}  target/release/tabrivet\n");
    ensure!(
        manifest.metadata()?.len() == line.len() as u64 && fs::read_to_string(manifest)? == line,
        "changed hosted worker manifest"
    );
    ensure!(path.metadata()?.len() < 1 << 20, "oversized hosted report");
    let bytes = fs::read(path)?;
    let saved: Value = serde_json::from_slice(&bytes)?;
    // A different platform's ln() may affect the last bit of a score. Require
    // the original JSON framing and exact digests of the underlying records.
    let mut canonical = serde_json::to_vec_pretty(&saved)?;
    canonical.push(b'\n');
    ensure!(
        canonical == bytes && scores::same(&saved, report),
        "changed hosted report"
    );
    Ok(())
}
