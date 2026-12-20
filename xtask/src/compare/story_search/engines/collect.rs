//! Complete one window before opening the next one. Only title CSVs
//! cross the process boundary; the supervisor retains all relevance labels.
use super::{
    Case, ENGINES, Export, FILE, ORDERS, Observation, QUERIES, Study, atlas, builds, digest,
    inputs, original, plan, positions,
};
use crate::{
    artifact,
    compare::{calls::Guard, invoke, save, story_search::collect},
    output_dir,
};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
};

fn batch(input: &Path, output: &Path, queries: usize) -> Result<()> {
    let mut reader = csv::Reader::from_path(input)?;
    let mut writer = csv::Writer::from_writer(File::create_new(output)?);
    writer.write_byte_record(reader.byte_headers()?)?;
    let mut selected = positions(queries).peekable();
    for (i, row) in reader.byte_records().enumerate() {
        let row = row?;
        if selected.next_if_eq(&i).is_some() {
            writer.write_byte_record(&row)?;
        }
    }
    ensure!(selected.next().is_none(), "missing timed queries");
    writer.flush()?;
    Ok(())
}

pub(super) fn run(input: &Path) -> Result<PathBuf> {
    ensure!(cfg!(unix), "fresh engine schedules require Unix ps");
    let prior = inputs()?;
    let source = original(&prior)?;
    let worker = artifact(
        "story-engines",
        &[
            "--release",
            "--manifest-path",
            "benchmarks/engines/Cargo.toml",
        ],
    )?;
    let mut study = Study {
        plan: plan(super::LOCK),
        worker_sha256: digest(&worker)?,
        cases: vec![],
    };
    ensure!(
        invoke(Command::new(&worker).arg("check"))? == json!({"checked":ENGINES}),
        "incomplete engine fixture"
    );
    let root = output_dir("story-engines.")?;
    println!("Saving engine comparison in {}", root.display());
    for (i, record) in source.records.iter().enumerate() {
        let window = &record.window;
        let split = &window.split;
        let dir = root.join(split);
        fs::create_dir(&dir)?;
        let stories = collect::partition(
            &input.join(format!("{split}.csv")),
            &dir,
            &prior.inputs[split],
        )?;
        ensure!(stories == window.stories, "changed story ordinals");
        let catalog = dir.join("catalog.csv");
        let queries = dir.join("queries.csv");
        let short = dir.join("batch.csv");
        let n = window.answers[1].len();
        batch(&queries, &short, n)?;
        let check_files = || -> Result<()> {
            ensure!(
                digest(&catalog)? == window.catalog_sha256
                    && digest(&queries)? == window.queries_sha256
                    && digest(&short)? == QUERIES[i]
                    && digest(&worker)? == study.worker_sha256,
                "changed title inputs or engine worker"
            );
            Ok(())
        };
        check_files()?;
        let command = |job: &str, arm: usize, titles: &Path, out: &Path| {
            let mut cmd = Command::new(&worker);
            cmd.env("RAYON_NUM_THREADS", "1")
                .args([job, ENGINES[arm]])
                .arg(&catalog)
                .arg(titles)
                .arg(out);
            cmd
        };
        let full = |arm| -> Result<Export> {
            let engine = ENGINES[arm];
            println!("{split} · {engine} · {n} queries");
            let path = dir.join(format!("{engine}.csv"));
            Ok(Export {
                report: invoke(&mut command("quality", arm, &queries, &path))?,
                csv_sha256: digest(&path)?,
                answers: collect::read(&path, n)?,
            })
        };
        let mut case = Case {
            split: split.clone(),
            catalog_sha256: window.catalog_sha256.clone(),
            queries_sha256: window.queries_sha256.clone(),
            batch_sha256: QUERIES[i].into(),
            results: [full(0)?, full(1)?, full(2)?],
            observations: Vec::new(),
            sha256: String::new(),
        };
        let expected = case.batches(window, i)?;
        check_files()?;
        let mut guard = Guard::new(&dir.join("builds.jsonl"))?;
        let mut serial = 0;
        for (round, order) in ORDERS.into_iter().enumerate() {
            println!(
                "{split} · round {round} · {}",
                order.map(|arm| ENGINES[arm]).join(" → ")
            );
            let triple = guard.triple(round, |position| {
                let arm = order[position];
                let path = dir.join(format!("timed-{serial}.csv"));
                serial += 1;
                let (mut process, report) = atlas::worker(&command("measure", arm, &short, &path))?;
                if !cfg!(any(target_os = "linux", target_os = "macos")) {
                    process.peak_rss_bytes = None;
                }
                let obs = Observation {
                    round,
                    process,
                    report: serde_json::from_value(report)?,
                    csv_sha256: digest(&path)?,
                };
                expected[arm].check(&obs, round, arm)?;
                Ok(obs)
            })?;
            case.observations.extend(triple);
        }
        check_files()?;
        case.sha256 = study.binding(&case)?;
        save(&dir.join("report.json"), &case.report(window, &expected)?)?;
        study.cases.push(case);
    }
    builds::save(&root.join(FILE), &study)?;
    Ok(root)
}
