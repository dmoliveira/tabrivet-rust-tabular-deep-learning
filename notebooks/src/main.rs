//! One source per lesson. Rust compiles the same statements that Evcxr runs.
//! Blocks of `//` lines become Markdown; blank lines delimit notebook cells.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{env, fs, path::Path};

mod candidates;
mod classification;
mod clicks;
mod counts;
mod decisions;
mod hybrid;
mod intervals;
mod ranking;
mod regression;
mod retail;
mod retrieval;
mod tuning;

#[derive(Parser)]
#[command(about = "Run Rust notebooks on the bundled data")]
struct Args {
    /// One lesson, or all lessons if omitted.
    #[arg(value_parser = ["classification", "regression", "counts", "intervals", "ranking", "retrieval", "tuning", "decisions", "retail", "clicks", "candidates", "hybrid"])]
    lesson: Option<String>,
    /// Also verify that the checked-in notebooks match their Rust source.
    #[arg(long)]
    check: bool,
    /// Regenerate clean .ipynb files instead of running the lessons.
    #[arg(long, conflicts_with = "check")]
    write: bool,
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
            cells.push(cell(2, false, KERNEL));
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

fn main() -> Result<()> {
    let args = Args::parse();
    env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("notebooks"))?;
    if !args.write {
        fs::create_dir_all("../runs")?;
    }
    macro_rules! lesson {
        ($name:ident) => {
            (
                stringify!($name),
                include_str!(concat!(stringify!($name), ".rs")),
                $name::run as fn(&Path) -> Result<()>,
            )
        };
    }
    for (name, source, run) in [
        lesson!(classification),
        lesson!(regression),
        lesson!(counts),
        lesson!(intervals),
        lesson!(ranking),
        lesson!(retrieval),
        lesson!(tuning),
        lesson!(decisions),
        lesson!(retail),
        lesson!(clicks),
        lesson!(candidates),
        lesson!(hybrid),
    ] {
        if args.lesson.as_ref().is_some_and(|chosen| chosen != name) {
            continue;
        }
        let path = format!("{name}.ipynb");
        if args.write {
            fs::write(&path, notebook(source)?)?;
            println!("Wrote notebooks/{path}");
            continue;
        }
        // Peak RSS covers an entire process. Give each lesson a fresh one
        // even when running the full suite, so earlier fits cannot bias it.
        if args.lesson.is_none() {
            let mut child = std::process::Command::new(env::current_exe()?);
            child.arg(name);
            if args.check {
                child.arg("--check");
            }
            ensure!(child.status()?.success(), "lesson failed: {path}");
            continue;
        }
        if args.check {
            ensure!(
                fs::read_to_string(&path)?.replace("\r\n", "\n") == notebook(source)?,
                "outdated {path}: regenerate with cargo notebooks --write"
            );
        }
        let dir = tempfile::Builder::new()
            .prefix("lab.")
            .tempdir_in("../runs")?
            .keep();
        println!("\n📓 {name} · {}", dir.display());
        let start = std::time::Instant::now();
        run(&dir).with_context(|| path)?;
        let elapsed = start.elapsed().as_secs_f64();
        let memory = tabrivet::ProcessMemory::capture();
        println!("⏱ Lesson · {:.1} ms · 📦 {memory}", elapsed * 1000.);
        let report = json!({
            "lesson": name,
            "elapsed_seconds": elapsed,
            "peak_rss_bytes": memory.peak_rss_bytes,
            "peak_rss_mib": memory.peak_rss_mib,
        });
        fs::write(dir.join("lesson.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}
