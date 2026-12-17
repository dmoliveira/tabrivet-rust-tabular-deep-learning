//! Export both CSVs before launching any probes. Rebuild the ranked files
//! from the full distributions, including the raw shared selection export.
use super::{JOBS, Training};
use crate::compare::{
    DigestWriter,
    calls::builds,
    class_session::Files,
    digest, fixtures, invoke,
    paired::{
        ensemble::{Dataset, temperature},
        exports::{check_mean, predictions, shortlist},
    },
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, fs, io::Write, path::Path, process::Command};

pub(super) type References = BTreeMap<String, String>;

fn names(dataset: &str, mode: &str) -> [String; 2] {
    ["", "-top"].map(|suffix| format!("{dataset}-{mode}{suffix}.csv"))
}

fn classes(dataset: &str) -> usize {
    match dataset {
        "spam" => 2,
        "digits" => 10,
        "msnbc" => 17,
        _ => unreachable!("fixed classifier schedule"),
    }
}

fn shared(dataset: &str) -> Dataset {
    match dataset {
        "spam" => Dataset::Spam,
        "digits" => Dataset::Digits,
        _ => unreachable!("fixed shared classifiers"),
    }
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
        let classes = classes(dataset);
        let served = predictions(full.as_bytes(), rows, classes)?;
        let raw;
        let keys = if mode == "scaled" {
            let d = shared(dataset);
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

// Many visitors have exactly the same features. Keep each distinct CSV
// line once, including its original decimal spelling and line terminator.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IndexedCsv {
    lines: Vec<String>,
    order: Vec<u16>,
}

impl IndexedCsv {
    fn expand(&self, rows: usize, classes: usize) -> Result<(Vec<f64>, String)> {
        ensure!(
            self.order.len() == rows + 1
                && self.order[0] == 0
                && (2..=rows + 1).contains(&self.lines.len())
                && self.lines.iter().all(|line| line.len() <= 1024
                    && line
                        .strip_suffix('\n')
                        .is_some_and(|s| !s.is_empty() && !s.contains(['\n', '\r']))),
            "unexpected member dictionary"
        );
        let mut hash = DigestWriter::default();
        hash.write_all(self.lines[0].as_bytes())?;
        let width = classes + 1;
        let unique = predictions(
            self.lines.concat().as_bytes(),
            self.lines.len() - 1,
            classes,
        )?;
        temperature::check_raw(&unique, classes)?;
        let mut values = Vec::with_capacity(rows * width);
        let mut next = 1;
        for &index in &self.order[1..] {
            let i = usize::from(index);
            ensure!(
                (1..=next).contains(&i) && i < self.lines.len(),
                "invalid member line"
            );
            next += usize::from(i == next);
            hash.write_all(self.lines[i].as_bytes())?;
            values.extend_from_slice(&unique[(i - 1) * width..i * width]);
        }
        ensure!(next == self.lines.len(), "unused member line");
        Ok((values, hash.finish()))
    }
}

// The hosted workflow exported the individual members after timing.
// Check each original CSV digest and recompute every mean independently
// of the benchmark executable, including the raw shared mean.
pub(super) fn check_members(base: &Path, fits: &Training, files: &References) -> Result<()> {
    let members: BTreeMap<String, IndexedCsv> =
        builds::read_bounded(base, "members.json.gz", "", 8 << 20)?;
    let manifest = fs::read_to_string(base.join("members.sha256"))?;
    ensure!(
        members.len() == 12 && manifest.lines().count() == 12,
        "expected twelve member exports"
    );
    for (dataset, mode, rows, _) in JOBS {
        let classes = classes(dataset);
        let read = |s: &str| -> Result<Vec<f64>> {
            let values = predictions(s.as_bytes(), rows, classes)?;
            temperature::check_raw(&values, classes)?;
            Ok(values)
        };
        let member = |key: &str| -> Result<Vec<f64>> {
            let name = format!("{dataset}-{key}.csv");
            let csv = members
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            let (values, hash) = csv.expand(rows, classes)?;
            let expected = format!("{hash}  runs/members/{name}");
            ensure!(manifest.lines().any(|l| l == expected), "changed {name}");
            Ok(values)
        };
        let reference = |mode| -> Result<Vec<f64>> {
            read(
                files
                    .get(&names(dataset, mode)[0])
                    .context("missing full export")?,
            )
        };
        let (parts, raw) = match mode {
            "solo" => continue,
            "mean" => (
                [reference("solo")?, member("7")?, member("123")?],
                reference(mode)?,
            ),
            "scaled" => (
                [member("head-0")?, member("head-1")?, member("head-2")?],
                read(fits.scaled.selection(shared(dataset)))?,
            ),
            _ => unreachable!("fixed classifier schedule"),
        };
        check_mean(classes, &parts, &raw)
            .with_context(|| format!("{dataset} {mode} disagrees with member exports"))?;
    }
    Ok(())
}

#[test]
fn member_replay_restores_original_lines_and_does_not_drop_repeated_visitors() -> Result<()> {
    let header = "prediction,probability_0,probability_1\n";
    let a = "1,0.10,0.9\n";
    let b = "0,0.5,0.5\n";
    let mut csv = IndexedCsv {
        lines: [header, a, b].map(String::from).into(),
        order: vec![0, 1, 1, 2, 1],
    };
    let (values, hash) = csv.expand(4, 2)?;
    assert_eq!(
        values,
        [1., 0.1, 0.9, 1., 0.1, 0.9, 0., 0.5, 0.5, 1., 0.1, 0.9]
    );
    assert_eq!(
        hash,
        super::sha256([header, a, a, b, a].concat().as_bytes())?
    );
    for bad in [
        vec![0, 1, 2],
        vec![0, 1, 1, 1, 1],
        vec![0, 2, 1, 2, 1],
        vec![0, 1, 0, 2, 1],
        vec![0, 1, 2, 3, 1],
    ] {
        csv.order = bad;
        assert!(csv.expand(4, 2).is_err());
    }
    Ok(())
}
