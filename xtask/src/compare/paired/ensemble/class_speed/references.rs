//! Export both CSVs before launching any probes. Rebuild the ranked files
//! from the full distributions, including the raw shared selection export.
use super::{JOBS, Training};
use crate::compare::{
    class_session::Files,
    digest, fixtures, invoke,
    paired::{
        ensemble::{Dataset, temperature},
        exports::{predictions, shortlist},
    },
};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path, process::Command};

pub(super) type References = BTreeMap<String, String>;

fn names(dataset: &str, mode: &str) -> [String; 2] {
    ["", "-top"].map(|suffix| format!("{dataset}-{mode}{suffix}.csv"))
}

pub(super) fn export(cli: &Path, root: &Path, out: &Path, models: &Value) -> Result<References> {
    let dir = out.join("references");
    fs::create_dir(&dir)?;
    let mut files = References::new();
    for (i, (dataset, mode, rows, k)) in JOBS.into_iter().enumerate() {
        let input = Files::new(root, i);
        let ids = &models[i]["model_sha256"];
        for (ranked, name) in [false, true].into_iter().zip(names(dataset, mode)) {
            let mut cmd = Command::new(cli);
            cmd.env("RAYON_NUM_THREADS", "1");
            if mode == "mean" {
                cmd.arg("ensemble").arg(&input.input);
                for model in &input.models {
                    cmd.arg("--model").arg(model);
                }
            } else {
                cmd.arg("predict")
                    .arg(&input.models[0])
                    .arg(&input.input)
                    .args(["--device", "cpu", "--threads", "1"]);
                if let Some(sidecar) = &input.temperature {
                    cmd.arg("--temperature").arg(sidecar);
                }
            }
            if ranked {
                cmd.arg("--top-k").arg(k.to_string());
            }
            let path = dir.join(&name);
            let r = invoke(cmd.args(["--batch-size", "512", "-o"]).arg(&path))?;
            let same = if mode == "mean" {
                r["stream"] == false && r["member_sha256"] == *ids
            } else {
                r["model_content_sha256"] == ids[0]
                    && r["member"].is_null()
                    && if mode == "scaled" {
                        r["shared_members"] == 3
                    } else {
                        r["shared_members"].is_null()
                    }
            };
            ensure!(
                same && r["rows"] == rows && r["threads"] == 1 && r["batch_size"] == 512,
                "unexpected CLI export for {name}"
            );
            files.insert(name, fs::read_to_string(path)?);
        }
    }
    Ok(files)
}

fn solo(raw: &[f64], classes: usize, dataset: &str, loss: f64) -> Result<()> {
    for row in raw.chunks_exact(classes + 1) {
        let p = &row[1..];
        ensure!(
            p.iter().enumerate().all(|(i, x)| !p[..i].contains(x)),
            "cannot reconstruct Solo logits from tied probabilities"
        );
    }
    let target = match dataset {
        "spam" => "spam",
        "digits" => "class",
        _ => "next",
    };
    let y = fixtures::labels(
        &fs::read(format!("examples/{dataset}/validation.csv"))?,
        target,
    )?;
    let scores = fixtures::score(&y, raw, classes)?;
    let exported = scores["log_loss"].as_f64().context("missing loss")?;
    ensure!(
        (exported - loss).abs() < 1e-10,
        "selected and exported validation losses differ"
    );
    Ok(())
}

pub(super) fn check(
    fits: &Training,
    files: &References,
    manifest: &mut Value,
    local: Option<&Path>,
) -> Result<()> {
    ensure!(files.len() == 2 * JOBS.len(), "incorrect reference count");
    if let Some(dir) = local {
        ensure!(
            fs::read_dir(dir.join("references"))?.count() == files.len(),
            "unexpected reference files"
        );
    }
    for (i, (dataset, mode, rows, k)) in JOBS.into_iter().enumerate() {
        let pair = names(dataset, mode);
        let [full, top] = pair
            .each_ref()
            .map(|name| files.get(name).context("missing reference"));
        let (full, top) = (full?, top?);
        let classes = match dataset {
            "spam" => 2,
            "digits" => 10,
            _ => 17,
        };
        let served = predictions(full.as_bytes(), rows, classes)?;
        let raw;
        let keys = if mode == "scaled" {
            let d = if dataset == "spam" {
                Dataset::Spam
            } else {
                Dataset::Digits
            };
            let selection = fits.scaled.selection(d);
            fits.scaled.check_full(d, rows, selection, Some(full))?;
            raw = predictions(selection.as_bytes(), rows, classes)?;
            &raw
        } else {
            &served
        };
        temperature::check_raw(keys, classes)?;
        if mode == "solo" {
            let first = &manifest["independent"][i / 2]["networks"][0];
            let selected = first["selected"].as_u64().context("selected epoch")? as usize;
            solo(
                keys,
                classes,
                dataset,
                first["validation_loss"][selected - 1]
                    .as_f64()
                    .context("selected loss")?,
            )?;
        }
        ensure!(
            shortlist(keys, &served, classes, k)? == top.as_bytes(),
            "wrong {dataset} {mode} ranked output"
        );
        for ((field, name), csv) in ["full_sha256", "top_sha256"]
            .into_iter()
            .zip(pair)
            .zip([full, top])
        {
            let hash = crate::install::sha256(csv.as_bytes())?;
            if let Some(dir) = local {
                ensure!(
                    digest(&dir.join("references").join(&name))? == hash,
                    "changed reference {name}"
                );
            }
            manifest["models"][i][field] = hash.into();
        }
    }
    Ok(())
}
