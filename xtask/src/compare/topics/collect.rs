use super::{
    FILE, Input, SEEDS, Study, TRACE, VOCAB, digest, methods, news, settings, trace::Split,
};
use crate::{
    compare::{
        atlas::worker,
        save,
        text::{Task, Workers},
    },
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

impl Workers {
    fn prepare_news(&self, root: &Path, test: bool, study: &mut Study) -> Result<()> {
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
}

fn hashes(data: &Path, split: &str) -> Result<BTreeMap<String, String>> {
    ["csv", "csr", "labels", "groups"]
        .into_iter()
        .map(|ext| Ok((ext.into(), digest(&data.join(format!("{split}.{ext}")))?)))
        .collect()
}

pub(super) fn run(library: Option<&Path>, test: bool) -> Result<PathBuf> {
    let workers = Workers::build(library)?;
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
        &mut news::archive(&root)?,
        &mut File::create_new(root.join("news.zip"))?,
    )?;
    workers.prepare_news(&root, false, &mut study)?;
    let data = root.join("news");
    let file = root.join(TRACE);
    let mut trace = BufWriter::new(GzEncoder::new(
        BufWriter::new(File::create_new(&file)?),
        Compression::fast(),
    ));
    Split::record(&root, "train", &study.inputs["train"], &[], &mut trace)?;
    for &method in methods(library.is_some()) {
        for seed in SEEDS {
            study
                .fits
                .push(workers.train(Task::News, &root, &data, method, seed)?);
        }
    }
    for &split in &super::SPLITS[1..if test { 3 } else { 2 }] {
        if split == "test" {
            // All artifacts and validation forecasts are frozen by this point.
            workers.prepare_news(&root, true, &mut study)?;
        }
        for fit in &mut study.fits {
            let rows = super::ROWS[if split == "validation" { 1 } else { 2 }];
            workers.export(Task::News, &root, &data, fit, split, rows)?;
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
