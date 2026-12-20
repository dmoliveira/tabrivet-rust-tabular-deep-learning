use super::{
    ENCODINGS, Encoded, FILE, Input, NAMES, SEEDS, SHA256, Study, TERMS, TRACE, Task, WIDTH,
    digest, methods, settings, trace::Split,
};
use crate::{
    compare::{atlas::worker, save, text::Workers},
    datasets::sentences,
    output_dir, ram_mib,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
};

fn check_files(root: &Path, split: &str, input: &Input) -> Result<()> {
    ensure!(
        digest(&root.join("sentences").join(format!("{split}.csv")))? == input.source["sha256"]
    );
    for (i, enc) in ENCODINGS.iter().enumerate() {
        let dir = root.join(enc);
        ensure!(digest(&dir.join("terms.txt"))? == TERMS[i]);
        for (ext, hash) in [
            ("csr", &input.encodings[i].csr_sha256),
            ("labels", &input.labels_sha256),
            ("groups", &input.groups_sha256),
        ] {
            ensure!(
                digest(&dir.join(format!("{split}.{ext}")))? == *hash,
                "changed {enc}/{split}.{ext}"
            );
        }
    }
    Ok(())
}

fn prepare(w: &Workers, root: &Path, s: &mut Study, test: bool) -> Result<()> {
    let mut cmd = w.prepare.command();
    cmd.env("SENTENCES_ARCHIVE", root.join("sentences.zip"))
        .arg("sentences")
        .arg(root);
    if test {
        cmd.arg("--include-test");
    }
    let (t, report) = worker(&cmd)?;
    ensure!(report["source_sha256"] == SHA256);
    s.preparation.push(t);
    for (i, split) in NAMES.into_iter().enumerate().take(if test { 4 } else { 2 }) {
        let source = &report["splits"][split];
        if let Some(input) = s.inputs.get(split) {
            ensure!(source == &input.source);
            check_files(root, split, input)?;
            continue;
        }
        let mut encodings = Vec::new();
        for enc in ENCODINGS {
            let (process, v) = worker(
                w.native
                    .command()
                    .arg("encode-sentiment")
                    .arg(root)
                    .arg(enc)
                    .arg(split),
            )?;
            ensure!(v["bags"] == source["distinct_bags"]);
            let e = Encoded {
                process,
                matrix: v["matrix"].clone(),
                active_histogram: serde_json::from_value(v["active_histogram"].clone())?,
                tokens: serde_json::from_value(v["tokens"].clone())?,
                known_tokens: serde_json::from_value(v["known_tokens"].clone())?,
                without_words: serde_json::from_value(v["without_words"].clone())?,
                csr_sha256: digest(&root.join(enc).join(format!("{split}.csr")))?,
            };
            println!(
                "{split} · {enc} · {} × {} · {} active · {:.2} ms · peak {}",
                source["rows"],
                e.matrix["columns"],
                e.matrix["nonzero"],
                1000. * e.process.wall_seconds,
                ram_mib(&json!(e.process.peak_rss_bytes))
            );
            encodings.push(e);
        }
        let input = Input {
            source: source.clone(),
            rows: serde_json::from_value(source["rows"].clone())?,
            encodings,
            labels_sha256: digest(&root.join(format!("words/{split}.labels")))?,
            groups_sha256: digest(&root.join(format!("words/{split}.groups")))?,
        };
        input.check(i)?;
        check_files(root, split, &input)?;
        s.inputs.insert(split.into(), input);
    }
    Ok(())
}

pub(super) fn run(library: Option<&Path>, test: bool) -> Result<PathBuf> {
    let w = Workers::build(library)?;
    let root = output_dir("sentiment.")?;
    println!("Saving sentiment study in {}", root.display());
    std::io::copy(
        &mut sentences::archive(&root)?,
        &mut File::create_new(root.join("sentences.zip"))?,
    )?;
    let mut s = Study {
        settings: settings(library.is_some()),
        workers: w.hashes()?,
        preparation: vec![],
        inputs: BTreeMap::new(),
        fits: BTreeMap::new(),
        scores: BTreeMap::new(),
        selected: String::new(),
        trace_sha256: String::new(),
    };
    prepare(&w, &root, &mut s, false)?;
    let mut trace = vec![Split::capture(&root, "train", &s)?];
    for (i, enc) in ENCODINGS.into_iter().enumerate() {
        let data = root.join(enc);
        let mut fits = vec![];
        println!("Fit {enc} · {} columns", WIDTH[i]);
        for &method in methods(library.is_some()) {
            for seed in SEEDS {
                fits.push(w.train(Task::Sentiment(WIDTH[i]), &data, &data, method, seed)?);
            }
        }
        s.fits.insert(enc.into(), fits);
    }
    for split in NAMES.into_iter().skip(1).take(if test { 3 } else { 1 }) {
        if split == "source_test" {
            // No test CSV exists before the validation forecasts and choice.
            ensure!(!s.selected.is_empty());
            prepare(&w, &root, &mut s, true)?;
        }
        for (i, enc) in ENCODINGS.into_iter().enumerate() {
            let data = root.join(enc);
            for f in s.fits.get_mut(enc).context("missing fits")? {
                w.export(
                    Task::Sentiment(WIDTH[i]),
                    &data,
                    &data,
                    f,
                    split,
                    s.inputs[split].rows,
                )?;
            }
        }
        let rows = Split::capture(&root, split, &s)?;
        let scores = rows.summarize(&s, split)?;
        if split == "validation" {
            s.selected = serde_json::from_value(scores["selected"].clone())?;
            println!("Lowest mean validation log loss ↓: {}", s.selected);
        }
        s.scores.insert(split.into(), scores);
        trace.push(rows);
    }
    ensure!(w.hashes()? == s.workers);
    for (split, input) in &s.inputs {
        check_files(&root, split, input)?;
    }
    let file = root.join(TRACE);
    let mut stream = GzEncoder::new(File::create_new(&file)?, Compression::default());
    serde_json::to_writer(&mut stream, &trace)?;
    stream.finish()?;
    s.trace_sha256 = digest(&file)?;
    save(&root.join(FILE), &serde_json::to_value(&s)?)?;
    Ok(root)
}
