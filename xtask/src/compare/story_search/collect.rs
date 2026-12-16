//! Keep the labels and source titles outside the CLI. Only the title
//! column, in original catalog or query order, crosses the process boundary.
use super::{
    Answers, Build, FILE, METHODS, Observation, Record, Study, Window, is_query, plan, trials,
};
use crate::{
    artifact,
    compare::{atlas, calls::builds, digest, invoke, save, topics},
    datasets::news,
    install::sha256,
    output_dir,
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashMap,
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
};

pub(super) fn partition(path: &Path, output: &Path, source: &topics::Input) -> Result<Vec<u16>> {
    let raw = fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(
        sha256(raw.as_slice())? == source.hashes["csv"],
        "different news input"
    );
    let mut reader = csv::Reader::from_reader(raw.as_slice());
    ensure!(
        reader
            .headers()?
            .iter()
            .eq(["timestamp", "story", "topic", "title"])
    );
    let mut writers = [
        csv::Writer::from_writer(File::create_new(output.join("catalog.csv"))?),
        csv::Writer::from_writer(File::create_new(output.join("queries.csv"))?),
    ];
    for writer in &mut writers {
        writer.write_record(["title"])?;
    }
    let mut groups = HashMap::new();
    let mut ordinals = Vec::new();
    for (i, record) in reader.records().enumerate() {
        let r = record?;
        let next = u16::try_from(groups.len())?;
        ordinals.push(*groups.entry(r[1].to_owned()).or_insert(next));
        writers[usize::from(is_query(i))].write_record([&r[3]])?;
    }
    for writer in &mut writers {
        writer.flush()?;
    }
    Ok(ordinals)
}

pub(super) fn read(path: &Path, n: usize) -> Result<Answers> {
    let mut reader = csv::Reader::from_path(path)?;
    ensure!(
        reader
            .headers()?
            .iter()
            .eq(["query_index", "rank", "index", "score"])
    );
    let mut lists = vec![vec![]; n];
    for hit in reader.deserialize::<(usize, usize, u32, f32)>() {
        let (q, rank, id, score) = hit?;
        let list = lists.get_mut(q).context("out-of-range query")?;
        ensure!(rank == list.len() + 1 && rank <= 10);
        list.push((id, score.to_bits()));
    }
    Ok(lists)
}

fn collect(
    input: &Path,
    dir: &Path,
    i: usize,
    source: &topics::Input,
    cli: &Path,
    reference: &Path,
) -> Result<Window> {
    let split = news::NAMES[i];
    fs::create_dir(dir)?;
    let stories = partition(&input.join(format!("{split}.csv")), dir, source)?;
    let catalog = dir.join("catalog.csv");
    let queries = dir.join("queries.csv");
    let mut window = Window {
        split: split.into(),
        source_sha256: source.hashes["csv"].clone(),
        catalog_sha256: digest(&catalog)?,
        queries_sha256: digest(&queries)?,
        stories,
        layout: serde_json::from_value(invoke(Command::new(reference).arg(dir))?)?,
        reference_csv_sha256: digest(&dir.join("reference.csv"))?,
        answers: [vec![], vec![]],
        observations: vec![],
    };
    window.check_source(i, source)?;
    for (round, method) in trials::schedule(&METHODS) {
        let arm = usize::from(method == "bm25");
        let output = dir.join(format!("{method}-{round}.csv"));
        println!("{split} · round {round} · {method}");
        let (mut process, mut report) = atlas::worker(
            Command::new(cli)
                .args(["text", "search"])
                .arg(&catalog)
                .arg("--query")
                .arg(&queries)
                .args([
                    "--text",
                    "title",
                    "--method",
                    method,
                    "--top-k",
                    "10",
                    "--max-index-mib",
                    "64",
                    "-o",
                ])
                .arg(&output),
        )?;
        if !cfg!(any(target_os = "linux", target_os = "macos")) {
            process.peak_rss_bytes = None;
        }
        ensure!(report["output"] == serde_json::to_value(&output)?);
        report
            .as_object_mut()
            .context("search report")?
            .remove("output");
        let csv_sha256 = digest(&output)?;
        if round == 0 {
            window.answers[arm] = read(&output, news::KEPT[i] / 5)?;
            if arm == 0 {
                ensure!(
                    csv_sha256 == window.reference_csv_sha256,
                    "TF-IDF differs from matrix path"
                );
            }
        } else {
            ensure!(
                csv_sha256 == window.observations[arm].csv_sha256,
                "changed search export"
            );
        }
        window.observations.push(Observation {
            round,
            method: method.into(),
            process,
            report,
            csv_sha256,
        });
    }
    Ok(window)
}

pub(super) fn run(input: &Path, prior: &topics::Study) -> Result<PathBuf> {
    let flags = ["--release", "--no-default-features"];
    let cli = artifact("tabrivet", &flags)?;
    let reference = artifact("story_reference", &flags)?;
    let build = Build {
        plan: plan(),
        cli_sha256: digest(&cli)?,
        reference_sha256: digest(&reference)?,
    };
    let out = output_dir("story-search.")?;
    println!("Saving headline comparison in {}", out.display());
    let mut records = Vec::new();
    for i in 1..=2 {
        let name = news::NAMES[i];
        let source = &prior.inputs[name];
        let window = collect(input, &out.join(name), i, source, &cli, &reference)?;
        let record = Record {
            sha256: build.binding(&window)?,
            window,
        };
        let report = record.verify(&build, i, source)?;
        // Complete and save the validation decision before opening test.csv.
        save(&out.join(format!("{name}.json")), &report)?;
        println!(
            "{name} · NDCG@10 ↑ {} → {}",
            report["quality"]["tfidf"]["at_k"][3]["ndcg"],
            report["quality"]["bm25"]["at_k"][3]["ndcg"]
        );
        records.push(record);
    }
    ensure!(build.cli_sha256 == digest(&cli)? && build.reference_sha256 == digest(&reference)?);
    builds::save(&out.join(FILE), &Study { build, records })?;
    Ok(out)
}
