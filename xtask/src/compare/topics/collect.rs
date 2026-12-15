use super::{
    Export, FILE, Fit, Input, SEEDS, Study, TRACE, VOCAB, digest, methods, news, settings,
    trace::Split,
};
use crate::{
    artifact, build,
    compare::{Worker, atlas::worker, save},
    output_dir, ram_mib,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

struct Workers {
    prepare: Worker,
    native: Worker,
    trees: Option<Worker>,
}

impl Workers {
    fn hashes(&self) -> Result<BTreeMap<String, String>> {
        let mut hashes = BTreeMap::from([
            ("prepare".into(), digest(&self.prepare.bin)?),
            ("topics".into(), digest(&self.native.bin)?),
        ]);
        if let Some(trees) = &self.trees {
            hashes.insert("trees".into(), digest(&trees.bin)?);
            hashes.insert("xgboost".into(), digest(trees.library.as_ref().unwrap())?);
        }
        Ok(hashes)
    }

    fn engine(&self, method: &str) -> &Worker {
        if method == "trees" {
            self.trees.as_ref().unwrap()
        } else {
            &self.native
        }
    }

    fn prepare(&self, root: &Path, test: bool, study: &mut Study) -> Result<()> {
        let mut cmd = self.prepare.command();
        cmd.env("NEWS_ARCHIVE", root.join("news.zip"))
            .arg("news")
            .arg(root);
        if test {
            cmd.arg("--include-test");
        }
        let (t, report) = worker(&cmd)?;
        ensure!(report["source_sha256"] == news::SHA256);
        study.preparation.push(t);
        let data = root.join("news");
        for (i, &split) in super::SPLITS
            .iter()
            .enumerate()
            .take(if test { 3 } else { 2 })
        {
            let source = &report["splits"][split];
            if let Some(known) = study.inputs.get(split) {
                ensure!(
                    known.source == *source && known.hashes == hashes(&data, split)?,
                    "earlier window changed during test preparation"
                );
                continue;
            }
            let (encoding, summary) =
                worker(self.native.command().arg("encode").arg(&data).arg(split))?;
            ensure!(
                digest(&data.join("terms.txt"))? == VOCAB,
                "training terms changed"
            );
            let groups = fs::read(data.join(format!("{split}.groups")))?;
            let mut sizes = vec![0usize; super::STORIES[i]];
            for &chunk in groups.as_chunks::<2>().0 {
                let id = usize::from(u16::from_le_bytes(chunk));
                *sizes.get_mut(id).context("unexpected story")? += 1;
            }
            sizes.sort_unstable();
            let input = Input {
                encoding,
                source: source.clone(),
                hashes: hashes(&data, split)?,
                matrix: summary["matrix"].clone(),
                topics: serde_json::from_value(summary["topics"].clone())?,
                active_histogram: serde_json::from_value(summary["active_histogram"].clone())?,
                story_sizes: sizes,
            };
            input.check(i)?;
            println!(
                "{split} · {} titles · {} active cells · encode {:.3} s · peak {}",
                source["rows"],
                input.matrix["nonzero"],
                input.encoding.wall_seconds,
                ram_mib(&json!(input.encoding.peak_rss_bytes))
            );
            study.inputs.insert(split.into(), input);
        }
        Ok(())
    }

    fn train(&self, root: &Path, method: &str, seed: u64) -> Result<Fit> {
        let dir = root.join(format!("{method}-{seed}"));
        fs::create_dir(&dir)?;
        let tree = method == "trees";
        let mut cmd = self.engine(method).command();
        cmd.arg(if tree { "news-fit" } else { "fit" })
            .arg(root.join("news"))
            .arg(&dir)
            .arg(seed.to_string());
        if !tree {
            cmd.arg(method);
        }
        let (process, history) = worker(&cmd)?;
        let path = dir.join(model_name(method));
        let fit = Fit {
            method: method.into(),
            seed,
            process,
            history,
            model_bytes: fs::metadata(&path)?.len(),
            model_sha256: digest(&path)?,
            exports: BTreeMap::new(),
        };
        fit.check()?;
        println!(
            "{method} · seed {seed} · best {} · {:.3} s · peak {}",
            fit.history["best_epoch"],
            fit.process.wall_seconds,
            ram_mib(&json!(fit.process.peak_rss_bytes))
        );
        Ok(fit)
    }

    fn export(&self, root: &Path, fit: &mut Fit, split: &str) -> Result<()> {
        let dir = fit.folder(root);
        let model = dir.join(model_name(&fit.method));
        ensure!(
            digest(&model)? == fit.model_sha256,
            "changed selected model"
        );
        let tree = fit.method == "trees";
        let (process, result) = worker(
            self.engine(&fit.method)
                .command()
                .arg(if tree { "news-predict" } else { "predict" })
                .arg(root.join("news"))
                .arg(&dir)
                .arg(split),
        )?;
        ensure!(
            digest(&model)? == fit.model_sha256
                && result["rows"] == super::ROWS[if split == "validation" { 1 } else { 2 }]
                && (tree || result["content_sha256"] == fit.history["content_sha256"])
        );
        fit.exports.insert(
            split.into(),
            Export {
                process,
                csv_sha256: digest(&dir.join(format!("{split}.csv")))?,
            },
        );
        Ok(())
    }
}

fn model_name(method: &str) -> &'static str {
    if method == "trees" {
        "trees.ubj"
    } else {
        "best.safetensors"
    }
}

fn hashes(data: &Path, split: &str) -> Result<BTreeMap<String, String>> {
    ["csv", "csr", "labels", "groups"]
        .into_iter()
        .map(|ext| Ok((ext.into(), digest(&data.join(format!("{split}.{ext}")))?)))
        .collect()
}

pub(super) fn run(library: Option<&Path>, test: bool) -> Result<PathBuf> {
    let workers = Workers {
        prepare: Worker::rust("prepare", artifact("xtask", &["--release", "-p", "xtask"])?),
        native: Worker::rust("TabRivet", build("topics", true)?),
        trees: library.map(Worker::trees).transpose()?,
    };
    let mut study = Study {
        version: 1,
        settings: settings(library.is_some()),
        workers: workers.hashes()?,
        preparation: vec![],
        inputs: BTreeMap::new(),
        fits: vec![],
        scores: BTreeMap::new(),
        selected: String::new(),
        trace_sha256: String::new(),
    };
    let root = output_dir("topics.")?;
    println!("Saving News study in {}", root.display());
    // Verify/download once before timing. Both stages recheck the same bytes.
    std::io::copy(
        &mut news::archive()?,
        &mut File::create_new(root.join("news.zip"))?,
    )?;
    workers.prepare(&root, false, &mut study)?;
    let file = root.join(TRACE);
    let mut trace = BufWriter::new(GzEncoder::new(
        BufWriter::new(File::create_new(&file)?),
        Compression::fast(),
    ));
    Split::record(&root, "train", &study.inputs["train"], &[], &mut trace)?;
    for &method in methods(library.is_some()) {
        for seed in SEEDS {
            study.fits.push(workers.train(&root, method, seed)?);
        }
    }
    for &split in &super::SPLITS[1..if test { 3 } else { 2 }] {
        if split == "test" {
            // All artifacts and validation forecasts are frozen by this point.
            workers.prepare(&root, true, &mut study)?;
        }
        for fit in &mut study.fits {
            workers.export(&root, fit, split)?;
        }
        let data = Split::record(&root, split, &study.inputs[split], &study.fits, &mut trace)?;
        let report = data.summarize(&study.inputs["train"], &study.fits)?;
        if split == "validation" {
            study.selected = serde_json::from_value(report["lowest_loss"].clone())?;
            println!("Lowest mean validation log loss ↓: {}", study.selected);
        }
        study.scores.insert(split.into(), report);
    }
    trace.into_inner()?.finish()?.flush()?;
    study.trace_sha256 = digest(&file)?;
    ensure!(workers.hashes()? == study.workers && digest(&root.join("news/terms.txt"))? == VOCAB);
    for (split, input) in &study.inputs {
        ensure!(
            hashes(&root.join("news"), split)? == input.hashes,
            "input changed: {split}"
        );
    }
    let manifest: Value = serde_json::to_value(&study)?;
    save(&root.join(FILE), &manifest)?;
    Ok(root)
}
