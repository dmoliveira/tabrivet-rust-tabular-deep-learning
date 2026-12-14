//! Stress query-level reuse with both realistic requests and inputs that
//! are shared by all candidates. Never include fixture generation in timing.
use super::{Case, Comparison, DRAWS, Focus, RANKS, Study, Task, digest, invoke, save, trials};
use crate::compare::{read_json, report::median};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path, process::Command};

const FILE: &str = "native-shuffles-queries.json";
const REPEAT: &str = "native-shuffles-web-repeat.json";
pub(super) const HEAD: &str = "| Data | Inputs tested | Row ms ↓ | Query ms ↓ | Paired Δ ms | Faster | Peak MiB ↓ · row → query |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n";
pub(super) const TASKS: [Task; 4] = [
    RANKS[0],
    RANKS[1],
    RANKS[2],
    Task {
        dataset: "wide",
        recipe: "ranking",
        rows: 30_000,
        inputs: &["context_num", "mixed", "candidate", "context_cat"],
        groups: &[
            "context_num",
            "context_cat",
            "mixed",
            "candidate",
            "mixed,candidate",
        ],
    },
];

impl Task {
    pub(super) fn context(&self) -> &'static str {
        match self.dataset {
            "cars" => "price,doors,boot",
            "retail" => "distinct_items",
            "msweb" => "seen_count",
            "wide" => "context_num,context_cat",
            _ => unreachable!("no shared context for {}", self.dataset),
        }
    }
}

impl Case {
    pub(super) fn check_context(&self, task: &Task) -> Result<()> {
        let report = self.context.as_ref().context("missing context report")?;
        let focus: Focus = serde_json::from_value(report.clone())?;
        focus.check(true, &[task.context()])?;
        ensure!(
            report["seed"] == 42
                && report["repeats"] == DRAWS
                && report["rows_seen"] == task.rows
                && focus.baseline == self.all["baseline"]
                && focus.groups[0].per_shuffle == [0.; DRAWS],
            "query-constant shuffle changed a result for {}",
            task.dataset
        );
        Ok(())
    }
}

// Query IDs are disjoint but share all 1,000 categorical levels. One
// variable is constant in only a third of queries. Every eleventh
// validation query has no positive candidates and consumes no draws.
fn fixture(out: &Path, bin: &Path) -> Result<()> {
    let dir = out.join("wide");
    fs::create_dir(&dir)?;
    for (name, queries, offset) in [("train", 1000, 0), ("validation", 3000, 1000)] {
        let mut file =
            std::io::BufWriter::new(fs::File::create_new(dir.join(format!("{name}.csv")))?);
        writeln!(file, "query,context_num,context_cat,mixed,candidate,grade")?;
        for q in 0..queries {
            for i in 0..10 {
                let candidate = (i * 7 + q * 3) % 10;
                let mixed = if q % 3 == 0 {
                    q % 7
                } else {
                    (candidate + q) % 10
                };
                let grade = if offset != 0 && q % 11 == 0 {
                    0
                } else {
                    candidate / 3
                };
                writeln!(
                    file,
                    "{:05},{},{:05},{mixed},{candidate},{grade}",
                    q + offset,
                    q % 97,
                    q % 1000
                )?;
            }
        }
        file.flush()?;
    }
    let yaml = dir.join("rank.yaml");
    fs::write(
        &yaml,
        include_str!("../../../../benchmarks/native/query.yaml"),
    )?;
    invoke(
        Command::new(bin)
            .arg("train")
            .arg(yaml)
            .args(["--quiet", "--run"])
            .arg(dir.join("ranking")),
    )?;
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct Run {
    threads: usize,
    #[serde(flatten)]
    study: Study,
}

pub(in crate::compare) struct Published {
    pub table: String,
    pub explorer: Value,
    // [thread setting][dataset][singletons / focused groups / context]
    pub time_percent: [[[f64; 3]; 5]; 2],
}

pub(super) fn published(dir: &Path, earlier: &Study) -> Result<Published> {
    use std::fmt::Write;
    let runs: [Run; 2] = serde_json::from_value(read_json(&dir.join(FILE))?)?;
    let repeat: [Run; 2] = serde_json::from_value(read_json(&dir.join(REPEAT))?)?;
    let mut table = String::new();
    let mut explorer = json!({});
    let mut time_percent = [[[0.; 3]; 5]; 2];
    for (i, run) in runs.iter().chain(&repeat).enumerate() {
        let second = i >= 2;
        let comparison = if second {
            Comparison::WebRepeat
        } else {
            Comparison::Queries
        };
        let study = &run.study;
        ensure!(
            run.threads == [1, 4, 4, 1][i]
                && study.worker_sha256
                    == "c2d081de7010b666a81cb473710c150bad19aa689d09e5db2a0e0210db0fdb0e"
                && study.previous_sha256.as_deref()
                    == Some("aed79d36b12cafdf6d120320bec0d4495b5e8f56d1b560c1022911a247eeea33"),
            "wrong query-shuffle workers or thread count"
        );
        let (_, timings) = study.summary(comparison)?;
        let title = if run.threads == 1 {
            "One thread"
        } else {
            "Four threads"
        };
        let suffix = if second { " · Web repeat" } else { "" };
        if i > 0 {
            table.push('\n');
        }
        write!(table, "**{title}{suffix}**\n\n{timings}")?;
        for (j, case) in study.cases.iter().enumerate() {
            let original = if second { 2 } else { j };
            if let Some(old) = earlier.cases.get(original) {
                case.same_reports(old)?;
            } else {
                ensure!(
                    case.content_sha256
                        == "085916faec227e2cb0688fa12c640990402845bd80c3add8b40794c1c4edf298"
                        && case.validation_sha256
                            == "c0e0e642f4f5aef4bdb0ec65d14f74606b0933b1140cdff4ec761f60de16a23a"
                        && case.all["baseline"]["ndcg_at_10"] == 1.
                        && digest(Path::new("benchmarks/native/query.yaml"))?
                            == "3f10957bed4b5570cdf0cf91311facf77a40c11a7c9808a8f3f3f459d3ad70b0",
                    "wrong high-cardinality control"
                );
            }
            if i > 0 {
                let first = &runs[0].study.cases[original];
                case.same_reports(first)?;
                ensure!(
                    case.context == first.context,
                    "context changed with threads"
                );
            }
            for (k, mode) in ["all", "focused", "context"].into_iter().enumerate() {
                let before = format!("previous_{mode}");
                let pairs = trials::series(&case.trials, &before, mode)?;
                let medians: [f64; 4] = std::array::from_fn(|c| {
                    median(&mut pairs.iter().map(|pair| pair[c]).collect::<Vec<_>>())
                });
                let (change, faster) = trials::paired_ms(&case.trials, &before, mode)?;
                let thread = usize::from(run.threads == 4);
                time_percent[thread][if second { 4 } else { j }][k] =
                    100. * medians[1] / medians[0];
                let id = if second { "repeat" } else { &case.dataset };
                explorer[id][mode][run.threads.to_string()] = json!({
                    "pairs": pairs, "medians": medians, "paired_ms": change, "faster": faster,
                });
            }
        }
    }
    Ok(Published {
        table,
        explorer,
        time_percent,
    })
}

pub(super) fn run(root: &Path, bin: &Path, control: &Path, web_repeat: bool) -> Result<()> {
    let out = crate::output_dir("shuffles.")?;
    let worker = digest(bin)?;
    let previous = digest(control)?;
    ensure!(worker != previous, "expected a different control build");
    let (comparison, order, file) = if web_repeat {
        (Comparison::WebRepeat, [4, 1], REPEAT)
    } else {
        fixture(&out, bin)?;
        (Comparison::Queries, [1, 4], FILE)
    };
    let mut runs: Vec<Run> = Vec::new();
    for threads in order {
        let mut cases = Vec::new();
        for (i, task) in comparison.tasks().iter().enumerate() {
            let source = if task.dataset == "wide" { &out } else { root };
            let case = task.measure(source, bin, Some(control), comparison, threads)?;
            case.check(task)?;
            case.check_context(task)?;
            if let Some(first) = runs.first() {
                let reference = &first.study.cases[i];
                case.same_reports(reference)?;
                ensure!(
                    case.context == reference.context,
                    "context changed with threads"
                );
            }
            println!(
                "{} · scoring threads: {threads} · {} timed processes",
                task.dataset,
                case.trials.len()
            );
            cases.push(case);
        }
        let study = Study {
            worker_sha256: worker.clone(),
            previous_sha256: Some(previous.clone()),
            cases,
        };
        let (_, table) = study.summary(comparison)?;
        println!("{table}");
        runs.push(Run { threads, study });
    }
    ensure!(
        worker == digest(bin)? && previous == digest(control)?,
        "worker changed"
    );
    save(&out.join(file), &serde_json::to_value(runs)?)?;
    println!("Verified {}", out.display());
    Ok(())
}
