//! Save the nine CLI files verbatim. Reconstruct each shortlist from the
//! Raw ranking keys and the probabilities in the corresponding full file.
use super::{DATASETS, Dataset, Fits, Request, batches};
use crate::compare::{digest, invoke, paired::exports::predictions};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path, process::Command};

pub(super) type Files = BTreeMap<String, String>;

pub(super) fn mode(scaled: bool) -> &'static str {
    if scaled { "scaled" } else { "raw" }
}

fn name(d: Dataset, scaled: bool, k: u64) -> String {
    let suffix = if k == 0 { "" } else { "-top" };
    format!("{}-{}{suffix}.csv", d.key(), mode(scaled))
}

pub(super) fn export(cli: &Path, base: &Path, out: &Path, models: &Value) -> Result<Files> {
    let dir = out.join("references");
    fs::create_dir(&dir)?;
    let mut files = Files::new();
    for (i, d) in DATASETS.into_iter().enumerate() {
        let model = &models[i];
        let input = base.join(d.key());
        let fit = input.join("shared");
        for (scaled, k) in d.answers() {
            let file = name(d, scaled, k);
            let path = dir.join(&file);
            let mut cmd = Command::new(cli);
            cmd.env("RAYON_NUM_THREADS", "1")
                .arg("predict")
                .arg(fit.join("best.safetensors"))
                .arg(input.join("validation.csv"))
                .args(["--device", "cpu", "--threads", "1", "--batch-size", "512"]);
            if scaled {
                cmd.arg("--temperature").arg(fit.join("temperature.json"));
            }
            if k != 0 {
                cmd.arg("--top-k").arg(k.to_string());
            }
            let r = invoke(cmd.arg("-o").arg(&path))?;
            ensure!(
                r["rows"] == model["inputs"]["validation"]["rows"]
                    && r["threads"] == 1
                    && r["batch_size"] == 512
                    && r["shared_members"] == 3
                    && r["member"].is_null()
                    && r["model_content_sha256"] == model["content_sha256"],
                "unexpected CLI prediction for {file}"
            );
            files.insert(file, fs::read_to_string(path)?);
        }
    }
    Ok(files)
}

fn shortlist(raw: &[f64], served: &[f64], classes: usize, k: usize) -> Result<Vec<u8>> {
    let mut writer = csv::WriterBuilder::new()
        .has_headers(false)
        .from_writer(vec![]);
    writer.write_record(
        (1..=k).flat_map(|i| [format!("class_rank_{i}"), format!("probability_rank_{i}")]),
    )?;
    let mut order: Vec<_> = (0..classes).collect();
    for (p, q) in raw
        .chunks_exact(classes + 1)
        .zip(served.chunks_exact(classes + 1))
    {
        order.sort_unstable_by(|&a, &b| {
            p[b + 1]
                .partial_cmp(&p[a + 1])
                .expect("checked probabilities")
                .then(a.cmp(&b))
        });
        let answer: Vec<_> = order[..k].iter().map(|&j| (j, q[j + 1])).collect();
        writer.serialize(answer)?;
    }
    Ok(writer.into_inner().map_err(|e| e.into_error())?)
}

pub(super) fn requests(
    fits: &Fits,
    models: &Value,
    files: &Files,
    local: Option<&Path>,
) -> Result<Vec<Request>> {
    ensure!(files.len() == 9, "expected nine reference files");
    if let Some(dir) = local {
        let dir = dir.join("references");
        ensure!(
            fs::read_dir(&dir)?.count() == files.len(),
            "wrong reference count"
        );
    }
    let mut work = Vec::new();
    for (i, d) in DATASETS.into_iter().enumerate() {
        let model = &models[i];
        let rows = serde_json::from_value(model["inputs"]["validation"]["rows"].clone())?;
        let get = |scaled, k| {
            files
                .get(&name(d, scaled, k))
                .context("missing reference CSV")
        };
        let raw = get(false, 0)?;
        fits.check_full(
            d,
            rows,
            raw,
            files.get(&name(d, true, 0)).map(String::as_str),
        )?;
        for (scaled, k) in d.answers() {
            let csv = get(scaled, k)?;
            if k > 0 {
                let parse = |text: &str| predictions(text.as_bytes(), rows, d.classes());
                let expected = shortlist(
                    &parse(raw)?,
                    &parse(get(scaled, 0)?)?,
                    d.classes(),
                    k as usize,
                )?;
                ensure!(expected == csv.as_bytes(), "wrong {d:?} shortlist");
            }
            let csv_sha256 = crate::install::sha256(csv.as_bytes())?;
            if let Some(dir) = local {
                let file = name(d, scaled, k);
                ensure!(
                    digest(&dir.join("references").join(&file))? == csv_sha256,
                    "changed {file}"
                );
            }
            for (route, batch) in batches(k) {
                work.push(Request {
                    dataset: d,
                    rows,
                    route,
                    batch,
                    scaled,
                    k,
                    passes: if batch == 1 { 64 } else { 128 },
                    calls_per_pass: rows.div_ceil(batch),
                    csv_sha256: csv_sha256.clone(),
                    model: i,
                });
            }
        }
    }
    ensure!(work.len() == 55);
    Ok(work)
}

#[test]
fn shortlist_uses_raw_rank_and_adjusted_values_even_when_two_round_to_zero() -> Result<()> {
    let raw = [2., 0., 1e-100, 0.6, 0.4, 0., 0.4, 0.3, 0., 0.3];
    let served = [2., 0., 0., 0.8, 0.2, 0., 0.6, 0.2, 0., 0.2];
    let csv = String::from_utf8(shortlist(&raw, &served, 4, 3)?)?;
    assert_eq!(
        csv.lines().skip(1).collect::<Vec<_>>(),
        ["2,0.8,3,0.2,1,0.0", "0,0.6,1,0.2,3,0.2"]
    );
    Ok(())
}
