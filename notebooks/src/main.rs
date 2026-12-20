//! One source per lesson. Rust compiles the same statements that Evcxr runs.
//! Blocks of `//` lines become Markdown; blank lines delimit notebook cells.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

mod airfoil;
mod bank;
mod bookmarks;
mod buckets;
mod candidates;
mod classification;
mod clicks;
mod confidence;
mod counts;
mod decisions;
mod digits;
mod diversity;
mod energy;
mod ensemble;
mod harbor;
mod headlines;
mod hybrid;
mod intervals;
mod kettle;
mod links;
mod listeners;
mod motion;
mod msweb;
#[cfg(not(feature = "torch"))]
mod petals;
#[cfg(not(feature = "torch"))]
mod prism;
#[cfg(not(feature = "torch"))]
mod prism_check;
mod ramps;
mod ranking;
mod regression;
mod repeats;
mod retail;
mod retrieval;
mod reviews;
mod reviews_editor;
mod robust;
mod shoppers;
mod shuffle;
mod similar;
mod snap;
mod snap_check;
mod spam;
mod spool;
mod stops;
mod suffix;
mod switches;
mod trolley;
mod tuning;

// Keep the command's accepted names, notebook sources and full-run order
// together. Registering a lesson here also adds it to --help.
type Lesson = (&'static str, &'static str, fn(&Path) -> Result<()>);

macro_rules! lessons {
    ($($(#[$attr:meta])* $name:ident),+ $(,)?) => {
        const LESSONS: &[Lesson] = &[$($(#[$attr])* (
            stringify!($name),
            include_str!(concat!(stringify!($name), ".rs")),
            $name::run,
        )),+];
    };
}

lessons!(
    classification,
    regression,
    counts,
    intervals,
    ranking,
    retrieval,
    tuning,
    decisions,
    retail,
    clicks,
    candidates,
    hybrid,
    msweb,
    confidence,
    links,
    repeats,
    robust,
    diversity,
    similar,
    digits,
    suffix,
    shuffle,
    energy,
    motion,
    spam,
    bank,
    shoppers,
    airfoil,
    headlines,
    reviews,
    buckets,
    ramps,
    ensemble,
    bookmarks,
    listeners,
    stops,
    harbor,
    #[cfg(not(feature = "torch"))]
    petals,
    trolley,
    spool,
    kettle,
    snap,
    #[cfg(not(feature = "torch"))]
    prism,
);

#[derive(Parser)]
#[command(about = "Run Rust notebooks on the bundled data")]
struct Args {
    /// One lesson, or all lessons if omitted.
    #[arg(value_parser = clap::builder::PossibleValuesParser::new(LESSONS.iter().map(|l| l.0)))]
    lesson: Option<String>,
    /// Also verify that the checked-in notebooks match their Rust source.
    #[arg(long)]
    check: bool,
    /// Regenerate clean .ipynb files instead of running the lessons.
    #[arg(long, conflicts_with = "check")]
    write: bool,
    /// New output folder. Defaults to a unique runs/lab.* directory.
    #[arg(long, conflicts_with = "write")]
    output: Option<PathBuf>,
}

const KERNEL: &str = r#":opt 2
:dep tabrivet = { path = ".." }
:dep lab = { package = "tabrivet-lab", path = "lab", features = ["evcxr"] }
:dep tempfile = "3"
:dep csv = "1.4""#;
const SETUP: &str = r#"std::fs::create_dir_all("../runs")?;
let run = tempfile::Builder::new().prefix("lab.").tempdir_in("../runs")?.keep();
println!("Outputs: {}", run.display());"#;

fn cell(id: usize, markdown: bool, text: &str) -> Value {
    let mut cell = json!({
        "cell_type": if markdown { "markdown" } else { "code" },
        "id": format!("cell-{id:02}"),
        "metadata": {},
        "source": text.split_inclusive('\n').collect::<Vec<_>>(),
    });
    if !markdown {
        cell["execution_count"] = Value::Null;
        cell["outputs"] = json!([]);
    }
    cell
}

fn notebook(source: &str) -> Result<String> {
    let normalized = source.replace("\r\n", "\n");
    let body = normalized
        .trim()
        .strip_prefix("pub fn run(run: &std::path::Path) -> anyhow::Result<()> {\n")
        .and_then(|s| s.strip_suffix("    Ok(())\n}"))
        .context("expected a lesson function")?;
    let mut cells = vec![];
    for block in body.trim_end().split("\n\n") {
        let markdown = block.starts_with("    //");
        // Evcxr can render a final expression (even a block returning
        // unit) over the text/plain alternative emitted with a chart.
        if !markdown && block.contains(".svg\"") {
            ensure!(
                block.trim_end().ends_with(';'),
                "end chart cell {} with a statement to keep its text alternative",
                cells.len()
            );
        }
        let mut lines = Vec::new();
        for line in block.lines() {
            let line = line
                .strip_prefix("    ")
                .context("expected indented cells")?;
            lines.push(if markdown {
                line.strip_prefix("//")
                    .context("mixed Markdown and Rust")?
                    .trim_start()
            } else {
                line
            });
        }
        cells.push(cell(cells.len(), markdown, &lines.join("\n")));
        if cells.len() == 1 {
            ensure!(markdown, "start each lesson with a title");
            cells.push(cell(1, true, "## ⚙️ Setup\nUse the Rust kernel in `notebooks/`. The first code cell compiles dependencies. Rerun the output-folder cell before refitting.\n\n**↑ Higher is better · ↓ Lower is better · ◎ Check the target.** Timers exclude compilation. Charts are saved as SVGs. Peak RAM covers the running kernel process."));
            // The Cargo wrapper's return type is stripped above. Extra
            // dependencies belong only in lessons that use them directly.
            let mut kernel = KERNEL.to_owned();
            if body.contains("anyhow::") {
                kernel.push_str("\n:dep anyhow = \"1\"");
            }
            if body.contains("sha2::") {
                kernel.push_str("\n:dep sha2 = \"0.11\"");
            }
            if body.contains("serde_json::") {
                kernel.push_str("\n:dep serde_json = \"1\"");
            }
            cells.push(cell(2, false, &kernel));
            cells.push(cell(3, false, SETUP));
        }
    }
    cells.push(cell(
        cells.len(),
        false,
        r#"println!("📦 {} · outputs: {}", tabrivet::ProcessMemory::capture(), run.display());"#,
    ));
    let nb = json!({
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Rust", "language": "rust", "name": "rust"},
            "language_info": {"name": "rust", "file_extension": ".rs", "mimetype": "text/rust"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    });
    Ok(serde_json::to_string_pretty(&nb)? + "\n")
}

#[derive(Serialize, Deserialize)]
struct Measurement {
    lesson: String,
    fits: usize,
    charts: usize,
    elapsed_seconds: f64,
    peak_rss_bytes: Option<u64>,
    peak_rss_mib: Option<f64>,
}

// Count actual outputs, including the model for each tuning trial and seed.
fn outputs(dir: &Path) -> Result<(usize, usize)> {
    let mut fits = 0;
    let mut charts = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            let (models, plots) = outputs(&entry.path())?;
            fits += models;
            charts += plots;
        } else if kind.is_file() {
            fits += usize::from(entry.file_name() == "best.safetensors");
            charts += usize::from(entry.path().extension().is_some_and(|x| x == "svg"));
        }
    }
    Ok((fits, charts))
}

// These lessons build indexes or retrieve products without fitting a model.
fn retrieval_files(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "harbor" => &[
            "bm25.safetensors",
            "tfidf.safetensors",
            "bm25.svg",
            "tfidf.svg",
        ],
        "trolley" => &["index.svg", "recall.svg", "shortlists.csv"],
        "spool" => &[
            "space.svg",
            "trace.svg",
            "zeros.svg",
            "visits.csv",
            "scores.csv",
        ],
        "snap" => &[
            "order.svg",
            "hits.svg",
            "reach.svg",
            "ranks.csv",
            "depths.csv",
            "buyers.csv",
        ],
        _ => return None,
    })
}

// The guide uses a small independent enumeration of every unequal pair.
// Check it against the actual training API outside the lesson timer.
fn check_preferences(root: &Path) -> Result<()> {
    let guide: Value = serde_json::from_slice(&fs::read(root.join("design/rank-pairs.json"))?)?;
    let config = tabrivet::Config::load(&root.join("examples/restaurants/ranking.yaml"))?;
    let scan = tabrivet::data::inspect(&config)?;
    let epochs = guide["epochs"]
        .as_array()
        .context("missing ranking schedule")?;
    let queries = scan
        .ranking_pairs
        .context("missing ranking counts")?
        .queries;
    ensure!(epochs.len() == 6 && queries == 72);
    for (epoch, order) in epochs.iter().enumerate() {
        let ids = order.as_array().context("missing diner indices")?;
        ensure!(ids.len() as u64 == queries);
        for (update, id) in ids.iter().enumerate() {
            let diner = &guide["diners"][id.as_u64().context("invalid diner index")? as usize];
            let view = scan.preview_query(&config, epoch as u32 + 1, update as u64 + 1)?;
            ensure!(
                diner["group"] == view.group
                    && diner["first_row"] == view.first_row
                    && diner["grades"] == json!(view.grades)
                    && diner["pairs"] == json!(view.pairs)
                    && diner["input_differences"] == json!(view.input_differences),
                "restaurant guide differs from epoch {} update {}",
                view.epoch,
                view.query
            );
        }
    }
    println!(
        "Checked all {} restaurant updates against the guide.",
        epochs.len() as u64 * queries
    );
    Ok(())
}

fn summary(dir: &Path, records: &[Measurement]) -> Result<()> {
    let mut file = csv::Writer::from_path(dir.join("lessons.csv"))?;
    let mut times = Vec::new();
    let mut peaks = Vec::new();
    for record in records {
        file.serialize(record)?;
        times.push((&record.lesson, record.elapsed_seconds));
        if let Some(peak) = record.peak_rss_mib {
            peaks.push((&record.lesson, peak));
        }
    }
    file.flush()?;
    println!("\n📊 {} lessons · {}", records.len(), dir.display());
    lab::bars(&dir.join("time.svg"), "Time per lesson (s) ↓", &times, 2)?;
    if peaks.len() == records.len() {
        lab::bars(
            &dir.join("ram.svg"),
            "Peak RAM per lesson (MiB) ↓",
            &peaks,
            2,
        )?;
    }
    println!("Measurements: {}", dir.join("lessons.csv").display());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = if args.write {
        None
    } else if let Some(path) = args.output {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&path)
            .with_context(|| format!("expected a new output folder: {}", path.display()))?;
        Some(path.canonicalize()?)
    } else {
        let runs = root.join("runs");
        fs::create_dir_all(&runs)?;
        Some(
            tempfile::Builder::new()
                .prefix("lab.")
                .tempdir_in(runs)?
                .keep(),
        )
    };
    env::set_current_dir(root.join("notebooks"))?;
    let mut suite = Vec::new();
    for &(name, source, run) in LESSONS {
        if args.lesson.as_ref().is_some_and(|chosen| chosen != name) {
            continue;
        }
        let path = format!("{name}.ipynb");
        let Some(dir) = &dir else {
            fs::write(&path, notebook(source)?)?;
            println!("Wrote notebooks/{path}");
            continue;
        };
        // Peak RSS covers an entire process. Give each lesson a fresh one
        // even when running the full suite, so earlier fits cannot bias it.
        if args.lesson.is_none() {
            let mut child = std::process::Command::new(env::current_exe()?);
            let output = dir.join(name);
            child.arg(name).arg("--output").arg(&output);
            if args.check {
                child.arg("--check");
            }
            ensure!(child.status()?.success(), "lesson failed: {path}");
            let data = fs::read(output.join("lesson.json"))?;
            let record: Measurement = serde_json::from_slice(&data)?;
            ensure!(record.lesson == name, "unexpected lesson report");
            suite.push(record);
            continue;
        }
        if args.check {
            ensure!(
                fs::read_to_string(&path)?.replace("\r\n", "\n") == notebook(source)?,
                "outdated {path}: regenerate with cargo notebooks --write"
            );
        }
        println!("\n📓 {name} · {}", dir.display());
        let start = std::time::Instant::now();
        run(dir).with_context(|| path)?;
        let elapsed = start.elapsed().as_secs_f64();
        let memory = tabrivet::ProcessMemory::capture();
        println!("⏱ Lesson · {:.1} ms · 📦 {memory}", elapsed * 1000.);
        let (fits, charts) = outputs(dir)?;
        if let Some(files) = retrieval_files(name) {
            ensure!(
                fits == 0
                    && charts == files.iter().filter(|f| f.ends_with(".svg")).count()
                    && files.iter().all(|file| dir.join(file).is_file()),
                "expected retrieval outputs and no model fits: {name}"
            );
        } else {
            ensure!(fits > 0 && charts > 0, "missing model or chart: {name}");
        }
        if args.check && name == "ranking" {
            check_preferences(root)?;
        }
        if args.check && name == "snap" {
            snap_check::verify(root, dir)?;
        }
        #[cfg(not(feature = "torch"))]
        if args.check && name == "prism" {
            prism_check::verify(root, dir)?;
        }
        if name == "headlines" {
            switches::export(dir, args.check.then(|| root.join("design/headlines.json")))?;
        }
        if name == "reviews" {
            reviews_editor::export(dir, args.check.then(|| root.join("design/reviews.json")))?;
        }
        if args.check && name == "retrieval" {
            ensure!(
                fs::read(dir.join("formats.csv"))?
                    == fs::read(root.join("design/shelf-formats.csv"))?,
                "the format comparisons in the playbook differ from the retrieval notebook"
            );
        }
        let report = Measurement {
            lesson: name.to_owned(),
            fits,
            charts,
            elapsed_seconds: elapsed,
            peak_rss_bytes: memory.peak_rss_bytes,
            peak_rss_mib: memory.peak_rss_mib,
        };
        fs::write(dir.join("lesson.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    if let Some(dir) = dir.filter(|_| args.lesson.is_none()) {
        summary(&dir, &suite)?;
    }
    Ok(())
}
