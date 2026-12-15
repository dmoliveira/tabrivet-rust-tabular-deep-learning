//! Quality, fit costs and serving costs have different units and denominators.
//! Feed both the printed tables and the interactive examples from verified exports.
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::paired::ensemble;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const DATASETS: [&str; 3] = ["Airfoil", "Spambase", "Digits"];
const ENGINES: [&str; 2] = ["TabRivet", "XGBoost"];
const SPLITS: [(&str, &str); 2] = [("validation", "Val"), ("test", "Test")];
const MEMBERS: [&str; 4] = ["Seed 42", "Seed 7", "Seed 123", "Mean"];
const MODES: [&str; 3] = ["Single", "Resident", "Stream"];

fn score_plot(task: &Value, split: &str, metric: &str) -> Result<Vec<Group>> {
    let mut groups = Vec::new();
    for (title, method) in ENGINES.into_iter().zip(list(&task["methods"])?) {
        let result = &method[split];
        let scores = list(&result["members"])?.iter().chain([&result["mean"]]);
        let bars = MEMBERS
            .into_iter()
            .zip(scores)
            .map(|(name, values)| Ok((name, number(&values[metric])?)))
            .collect::<Result<_>>()?;
        groups.push(Group { title, bars });
    }
    Ok(groups)
}

fn scores(task: &Value, write_files: bool) -> Result<Value> {
    let name = task["dataset"].as_str().context("dataset")?;
    let metrics: &[(&str, &str)] = match name {
        "airfoil" => &[
            ("rmse", "RMSE ↓"),
            ("mae", "MAE ↓"),
            ("sweep_rmse", "Sweep RMSE ↓"),
        ],
        "spam" => &[
            ("log_loss", "Log loss ↓"),
            ("brier_score", "Brier ↓"),
            ("accuracy", "Accuracy ↑"),
            ("average_precision", "AP ↑"),
        ],
        "digits" => &[
            ("log_loss", "Log loss ↓"),
            ("brier_score", "Brier ↓"),
            ("accuracy", "Accuracy ↑"),
            ("macro_f1", "Macro F1 ↑"),
        ],
        _ => anyhow::bail!("unknown task"),
    };
    let mut table = String::from("| Split | Engine | Prediction |");
    for (_, title) in metrics {
        write!(table, " {title} |")?;
    }
    writeln!(
        table,
        " Δ primary ↓ |\n| --- | --- | --- |{}",
        " ---: |".repeat(metrics.len() + 1)
    )?;
    let mut methods = Vec::new();
    for (engine, method) in ENGINES.into_iter().zip(list(&task["methods"])?) {
        ensure!(method["engine"] == engine);
        let mut view = json!({"engine":engine, "selected":method["selected_mean"],
            "recommend":method["recommend_mean"]});
        for (key, split) in SPLITS {
            let result = &method[key];
            let members = list(&result["members"])?;
            let complete = members.iter().chain([&result["mean"]]);
            let repeated =
                result["distinct_exports"] == 1 && complete.clone().all(|s| s == &members[0]);
            for (i, scores) in complete.enumerate() {
                let label = if repeated { "All four" } else { MEMBERS[i] };
                write!(table, "| {split} | {engine} | {label} |")?;
                for (metric, _) in metrics {
                    write!(table, " {:.6} |", number(&scores[metric])?)?;
                }
                if i == 3 {
                    writeln!(table, " — |")?;
                } else {
                    writeln!(
                        table,
                        " {:+.6} |",
                        number(&result["deltas"][i][metrics[0].0])?
                    )?;
                }
                if repeated {
                    break;
                }
            }
            view[key] = json!({"members":members,"mean":result["mean"],"rows":result["rows"],
                "change":result["primary_percent"],"passes":result["passes"],
                "mean_member_loss":result["mean_member_loss"],"repeated":repeated});
        }
        methods.push(view);
    }
    generated(&format!("design/ensemble-{name}.md"), &table, write_files)?;
    Ok(json!({"metrics": metrics,"methods": methods}))
}

fn decisions(tasks: &[Value], write_files: bool) -> Result<()> {
    let mut table = String::from(
        "| Data | Split | Mean of scores ↓ | Score of mean ↓ | Δ vs 42 ↓ | Lower / tied / higher | Pass? |\n| --- | --- | ---: | ---: | ---: | ---: | --- |\n",
    );
    for (name, task) in DATASETS.into_iter().zip(tasks) {
        let metric = task["primary"].as_str().context("primary score")?;
        let method = &task["methods"][0];
        ensure!(method["engine"] == "TabRivet");
        for (key, split) in SPLITS {
            let s = &method[key];
            let rows = &s["rows"];
            writeln!(
                table,
                "| {name} | {split} | {:.6} | {:.6} | {:+.2}% | {} / {} / {} | {} |",
                number(&s["mean_member_loss"])?,
                number(&s["mean"][metric])?,
                number(&s["primary_percent"])?,
                rows["lower"],
                rows["tie"],
                rows["higher"],
                if s["passes"].as_bool().context("decision")? {
                    "Yes"
                } else {
                    "No"
                }
            )?;
        }
    }
    generated("design/ensemble-decisions.md", &table, write_files)
}

fn milliseconds(process: &Value) -> Result<String> {
    Ok(format!(
        "{:.2} / {:.3}",
        number(&process["wall_seconds"])? * 1000.,
        number(&process["peak_rss_bytes"])? / 1_048_576.
    ))
}

fn costs(tasks: &[Value], write_files: bool) -> Result<()> {
    let mut fits = String::from(
        "| Data | Engine | Seed | Best / ran | Model bytes ↓ | Fit ↓ | Val export ↓ | Test export ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut totals = String::from(
        "| Data | Engine | Model bytes ↓ | Fit sum (s) ↓ | Highest fit peak (MiB) ↓ | Val export ↓ | Test export ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (name, task) in DATASETS.into_iter().zip(tasks) {
        for (engine, method) in ENGINES.into_iter().zip(list(&task["methods"])?) {
            let cost = &method["costs"];
            for f in list(&cost["members"])? {
                writeln!(
                    fits,
                    "| {name} | {engine} | {} | {} / {} | {} | {} | {} | {} |",
                    f["seed"],
                    f["selected"],
                    f["epochs"],
                    grouped(f["model_bytes"].as_u64().context("model bytes")?),
                    milliseconds(&f["fit"])?,
                    milliseconds(&f["exports"]["validation"])?,
                    milliseconds(&f["exports"]["test"])?
                )?;
            }
            let export = |split: &str| {
                if engine == "TabRivet" {
                    milliseconds(&task["mean_exports"][split])
                } else {
                    Ok("—".to_owned())
                }
            };
            writeln!(
                totals,
                "| {name} | {engine} | {} | {:.3} | {:.3} | {} | {} |",
                grouped(cost["model_bytes"].as_u64().context("total bytes")?),
                number(&cost["fit_seconds"])?,
                number(&cost["max_fit_peak_bytes"])? / 1_048_576.,
                export("validation")?,
                export("test")?
            )?;
        }
    }
    generated("design/ensemble-fits.md", &fits, write_files)?;
    generated("design/ensemble-totals.md", &totals, write_files)
}

fn modes(work: &Value) -> [&Value; 3] {
    [
        &work["resident"]["before"],
        &work["resident"]["after"],
        &work["stream"]["after"],
    ]
}

fn serving(tasks: &[Value], write_files: bool) -> Result<()> {
    let mut table = String::from(
        "| Data | Rows | Mode | Load ↓ | Predict ↓ | Wall ↓ | Peak bytes ↓ | MiB ↓ |\n| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut deltas = String::from(
        "| Data | Rows | Change | Δ load ↓ | Δ predict ↓ | Δ wall ↓ | Δ bytes ↓ | Δ MiB ↓ |\n| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer = Vec::new();
    for (name, task) in DATASETS.into_iter().zip(tasks) {
        let mut workloads = Vec::new();
        for work in list(&task["serving"])? {
            let rows = grouped(work["rows"].as_u64().context("rows")?);
            let values = modes(work);
            for (mode, m) in MODES.into_iter().zip(values) {
                writeln!(
                    table,
                    "| {name} | {rows} | {mode} | {:.3} | {:.3} | {:.3} | {} | {:.3} |",
                    number(&m["load_ms"])?,
                    number(&m["predict_ms"])?,
                    number(&m["wall_ms"])?,
                    grouped(number(&m["peak_bytes"])? as u64),
                    number(&m["peak_mib"])?
                )?;
            }
            let changes = ["resident", "stream", "reload"].map(|p| &work[p]["delta"]);
            for (label, m) in ["S → R", "S → D", "R → D"].into_iter().zip(changes) {
                writeln!(
                    deltas,
                    "| {name} | {rows} | {label} | {:+.3} | {:+.3} | {:+.3} | {:+.0} | {:+.3} |",
                    number(&m["load_ms"])?,
                    number(&m["predict_ms"])?,
                    number(&m["wall_ms"])?,
                    number(&m["peak_bytes"])?,
                    number(&m["peak_mib"])?
                )?;
            }
            workloads.push(json!({"rows":work["rows"],"values":values,"changes":changes}));
        }
        viewer.push(json!({"name":name,"workloads":workloads}));
    }
    generated("design/ensemble-serving.md", &table, write_files)?;
    generated("design/ensemble-deltas.md", &deltas, write_files)?;
    generated(
        "design/ensemble-cost.json",
        &(serde_json::to_string(&viewer)? + "\n"),
        write_files,
    )
}

fn process_plot(tasks: &[Value], metric: &str) -> Result<Vec<Group>> {
    let mut groups = Vec::new();
    for (title, task) in DATASETS.into_iter().zip(tasks) {
        let full = &task["serving"][1];
        ensure!(full["copies"] == 32);
        let bars = MODES
            .into_iter()
            .zip(modes(full))
            .map(|(name, m)| Ok((name, number(&m[metric])?)))
            .collect::<Result<_>>()?;
        groups.push(Group { title, bars });
    }
    Ok(groups)
}

pub(super) fn figures(data: &Path, write_files: bool) -> Result<Vec<(&'static str, String)>> {
    let report = ensemble::verified(data)?;
    let tasks = list(&report["datasets"])?;
    let mut viewer = Vec::new();
    for (title, task) in DATASETS.into_iter().zip(tasks) {
        let mut view = scores(task, write_files)?;
        view["name"] = title.into();
        viewer.push(view);
    }
    generated(
        "design/ensemble.json",
        &(serde_json::to_string(&viewer)? + "\n"),
        write_files,
    )?;
    decisions(tasks, write_files)?;
    costs(tasks, write_files)?;
    serving(tasks, write_files)?;
    let mut plots = Vec::new();
    for (file, task, split, key, title, subtitle) in [
        (
            "ensemble-airfoil",
            0,
            "validation",
            "rmse",
            "RMSE (dB)",
            "Airfoil · 307 validation readings",
        ),
        (
            "ensemble-mae",
            0,
            "validation",
            "mae",
            "MAE (dB)",
            "Airfoil · 307 validation readings",
        ),
        (
            "ensemble-spam",
            1,
            "test",
            "log_loss",
            "Log loss (nats)",
            "Spambase · 855 test messages",
        ),
        (
            "ensemble-digits",
            2,
            "test",
            "log_loss",
            "Log loss (nats)",
            "Digits · 1,797 test images",
        ),
    ] {
        plots.push((
            file,
            panel(
                title,
                subtitle,
                false,
                5,
                &score_plot(&tasks[task], split, key)?,
            )?,
        ));
    }
    for (file, key, title) in [
        ("ensemble-wall", "wall_ms", "Wall time (ms)"),
        ("ensemble-ram", "peak_mib", "Peak RAM (MiB)"),
    ] {
        plots.push((
            file,
            panel(
                title,
                "Validation ×32 · six processes per mode",
                false,
                3,
                &process_plot(tasks, key)?,
            )?,
        ));
    }
    Ok(plots)
}
