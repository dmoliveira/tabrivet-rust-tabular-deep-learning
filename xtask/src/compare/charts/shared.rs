//! The chapter, interactive comparisons and charts use the same verified
//! records. Keep percentage changes distinct from differences in loss.
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::paired::ensemble::shared;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const DATA: [&str; 3] = ["Airfoil", "Spambase", "Digits"];
const MODES: [(&str, &str); 3] = [("S", "Single"), ("I", "Separate"), ("H", "Shared")];
const SPLITS: [(&str, &str); 2] = [("validation", "Validation"), ("test", "Test")];
const PAIRS: [(&str, &str); 3] = [
    ("H_vs_I", "I → H"),
    ("H_vs_S", "S → H"),
    ("I_vs_S", "S → I"),
];

fn count(v: &Value) -> Result<String> {
    Ok(grouped(v.as_u64().context("missing count")?))
}

fn group(title: &'static str, value: impl Fn(&str) -> Result<f64>) -> Result<Group> {
    let bars = MODES
        .into_iter()
        .map(|(key, name)| Ok((name, value(key)?)))
        .collect::<Result<_>>()?;
    Ok(Group { title, bars })
}

fn yes(v: &Value) -> Result<&'static str> {
    Ok(if v.as_bool().context("decision")? {
        "Yes"
    } else {
        "No"
    })
}

fn members(d: &Value, write: bool) -> Result<()> {
    let id = d["dataset"].as_str().context("dataset")?;
    let metrics: &[(&str, &str)] = match id {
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
        _ => anyhow::bail!("unexpected dataset"),
    };
    let mut table = String::from("| Split | Prediction |");
    for (_, label) in metrics {
        write!(table, " {label} |")?;
    }
    writeln!(table, "\n| --- | --- |{}", " ---: |".repeat(metrics.len()))?;
    for (split, name) in SPLITS {
        for (m, label) in [
            ("S", "Seed 42 · S"),
            ("I7", "Seed 7"),
            ("I123", "Seed 123"),
            ("I", "Separate mean · I"),
            ("H0", "Shared 0"),
            ("H1", "Shared 1"),
            ("H2", "Shared 2"),
            ("H", "Shared mean · H"),
        ] {
            write!(table, "| {name} | {label} |")?;
            for (k, _) in metrics {
                write!(table, " {:.6} |", number(&d[split]["metrics"][m][k])?)?;
            }
            table.push('\n');
        }
    }
    generated(&format!("design/shared-{id}.md"), &table, write)
}

fn choices(tasks: &[Value], write: bool) -> Result<()> {
    let mut table = String::from(
        "| Data | Compare | Bytes ↓ | Validation: first / second ↓ | Test: first / second ↓ | Pass both? |\n| --- | --- | ---: | ---: | ---: | --- |\n",
    );
    let mut errors = String::from(
        "| Data | Split | Compare | Lower | Equal | Higher |\n| --- | --- | --- | ---: | ---: | ---: |\n",
    );
    let mut averages = String::from(
        "| Data | Split | Mean | Average member loss ↓ | Loss of mean ↓ |\n| --- | --- | --- | ---: | ---: |\n",
    );
    let mut viewer = Vec::new();
    for (name, d) in DATA.into_iter().zip(tasks) {
        members(d, write)?;
        let first = d["primary"].as_str().context("loss")?;
        let second = d["secondary"].as_str().context("secondary loss")?;
        let bytes = |m: &str| number(&d["costs"][m]["best_bytes"]);
        let mut view = json!({"name":name,"bytes":[bytes("S")?,bytes("I")?,bytes("H")?],
            "metrics":if first=="rmse" {["RMSE (dB)","MAE (dB)"]} else {["Log loss","Brier"]},
            "selected":d["selected"], "recommended":d["recommended"]});
        for (key, comparison) in PAIRS {
            let base = d["serving"][0][key]["before"].as_str().context("base")?;
            let candidate = d["serving"][0][key]["after"]
                .as_str()
                .context("candidate")?;
            let change = 100. * (bytes(candidate)? / bytes(base)? - 1.);
            write!(table, "| {name} | {comparison} | {change:+.2}% |")?;
            for (split, label) in SPLITS {
                let pair = &d[split]["comparisons"][key];
                write!(
                    table,
                    " {:+.2}% / {:+.2}% |",
                    number(&pair["primary_percent"])?,
                    number(&pair["secondary_percent"])?
                )?;
                let r = &pair["rows"];
                writeln!(
                    errors,
                    "| {name} | {label} | {comparison} | {} | {} | {} |",
                    count(&r["lower"])?,
                    count(&r["equal"])?,
                    count(&r["higher"])?
                )?;
            }
            writeln!(table, " {} |", yes(&d["recommended"][key])?)?;
        }
        for (split, label) in SPLITS {
            for m in ["I", "H"] {
                writeln!(
                    averages,
                    "| {name} | {label} | {m} | {:.6} | {:.6} |",
                    number(&d[split]["mean_member_losses"][m][first])?,
                    number(&d[split]["metrics"][m][first])?
                )?;
            }
            let metrics = MODES.map(|(m, _)| {
                let v = &d[split]["metrics"][m];
                [&v[first], &v[second]]
            });
            view[split] = json!({"rows":d[split]["rows"], "metrics":metrics,
                "comparisons":d[split]["comparisons"]});
        }
        viewer.push(view);
    }
    generated("design/shared-choices.md", &table, write)?;
    generated("design/shared-rows.md", &errors, write)?;
    generated("design/shared-means.md", &averages, write)?;
    generated(
        "design/shared-choices.json",
        &(serde_json::to_string(&viewer)? + "\n"),
        write,
    )
}

fn resources(tasks: &[Value], write: bool) -> Result<()> {
    let mut models = String::from(
        "| Data | Mode | Parameters | Best bytes ↓ | Fit ms ↓ | Peak bytes ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut fits = String::from(
        "| Data | Fit | Best / ran | Updates | Best bytes ↓ | Fit ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut serving = String::from(
        "| Data | Rows | Mode | Load ms ↓ | Predict ms ↓ | Wall ms ↓ | Peak bytes ↓ | Peak MiB ↓ |\n| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut differences = String::from(
        "| Data | Rows | Compare | Load ms ↓ | Predict ms ↓ | Paired % ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer = Vec::new();
    for (name, d) in DATA.into_iter().zip(tasks) {
        for (m, label) in MODES {
            let c = &d["costs"][m];
            writeln!(
                models,
                "| {name} | {label} | {} | {} | {:.3} | {} | {:.3} |",
                count(&c["parameters"])?,
                count(&c["best_bytes"])?,
                number(&c["fit_wall_ms"])?,
                count(&c["fit_peak_bytes"])?,
                number(&c["fit_peak_mib"])?
            )?;
            if m == "S" {
                continue;
            }
            for f in list(&c["fits"])? {
                writeln!(
                    fits,
                    "| {name} | {m} · seed {} | {} / {} | {} | {} | {:.3} | {:.3} |",
                    f["seed"],
                    f["selected_epoch"],
                    f["epochs"],
                    count(&f["updates"])?,
                    count(&f["model_bytes"])?,
                    number(&f["process"]["wall_seconds"])? * 1000.,
                    number(&f["process"]["peak_rss_bytes"])? / 1_048_576.
                )?;
            }
        }
        for w in list(&d["serving"])? {
            let rows = count(&w["rows"])?;
            for (m, label) in MODES {
                let metric = |k: &str| median(w, m, k);
                writeln!(
                    serving,
                    "| {name} | {rows} | {label} | {:.3} | {:.3} | {:.3} | {} | {:.3} |",
                    metric("load_ms")?,
                    metric("predict_ms")?,
                    metric("wall_ms")?,
                    grouped(metric("peak_bytes")? as u64),
                    metric("peak_mib")?
                )?;
            }
            for (key, label) in PAIRS {
                let delta = |metric: &str| -> Result<_> {
                    let v = &w[key][metric];
                    Ok(format!(
                        "{:+.3} · {}/6",
                        number(&v["paired_delta"])?,
                        v["wins"]
                    ))
                };
                writeln!(
                    differences,
                    "| {name} | {rows} | {label} | {} | {} | {:+.2}% | {} | {} |",
                    delta("load_ms")?,
                    delta("predict_ms")?,
                    number(&w[key]["paired_predict_percent"])?,
                    delta("wall_ms")?,
                    delta("peak_mib")?
                )?;
            }
            viewer.push(json!({"name":name,"rows":w["rows"],"copies":w["copies"],
                "costs":{"single":w["H_vs_S"],"separate":w["H_vs_I"]}}));
        }
    }
    generated("design/shared-models.md", &models, write)?;
    generated("design/shared-fits.md", &fits, write)?;
    generated("design/shared-serving.md", &serving, write)?;
    generated("design/shared-differences.md", &differences, write)?;
    let interactive = json!({"windows":viewer, "order":shared::ORDERS});
    generated(
        "design/shared-serving.json",
        &(serde_json::to_string(&interactive)? + "\n"),
        write,
    )
}

fn median(w: &Value, mode: &str, metric: &str) -> Result<f64> {
    let (first, other) = match mode {
        "S" => (
            &w["H_vs_S"][metric]["previous"],
            &w["I_vs_S"][metric]["previous"],
        ),
        "I" => (
            &w["H_vs_I"][metric]["previous"],
            &w["I_vs_S"][metric]["current"],
        ),
        _ => (
            &w["H_vs_I"][metric]["current"],
            &w["H_vs_S"][metric]["current"],
        ),
    };
    ensure!(first == other, "unmatched paired observations");
    number(first)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let report = shared::verified(dir)?;
    let tasks = list(&report["datasets"])?;
    choices(tasks, write)?;
    resources(tasks, write)?;
    let mut plots = vec![];
    for (id, title, subtitle, task, metric) in [
        (
            "shared-airfoil",
            "RMSE (dB)",
            "Airfoil · individual frequency readings",
            0,
            "rmse",
        ),
        (
            "shared-mae",
            "MAE (dB)",
            "Airfoil · individual frequency readings",
            0,
            "mae",
        ),
        (
            "shared-spam",
            "Log loss (nats)",
            "Spambase · binary probabilities",
            1,
            "log_loss",
        ),
        (
            "shared-digits",
            "Log loss (nats)",
            "Digits · ten class probabilities",
            2,
            "log_loss",
        ),
    ] {
        let groups = SPLITS
            .into_iter()
            .map(|(split, name)| group(name, |m| number(&tasks[task][split]["metrics"][m][metric])))
            .collect::<Result<Vec<_>>>()?;
        plots.push((id, panel(title, subtitle, false, 5, &groups)?));
    }
    for (id, title, key, digits) in [
        ("shared-bytes", "Model bytes", "best_bytes", 0),
        ("shared-fit", "Fit peak (MiB)", "fit_peak_mib", 3),
        ("shared-predict", "Predict (ms)", "predict_ms", 3),
        ("shared-ram", "Peak RAM (MiB)", "peak_mib", 3),
    ] {
        let fit = matches!(key, "best_bytes" | "fit_peak_mib");
        let subtitle = match key {
            "best_bytes" => "Deployed files · weights and fitted profiles",
            "fit_peak_mib" => "One run per fit · highest of separate peaks",
            _ => "Validation ×32 · six processes per mode",
        };
        let groups = DATA
            .into_iter()
            .zip(tasks)
            .map(|(name, d)| {
                group(name, |m| {
                    if fit {
                        number(&d["costs"][m][key])
                    } else {
                        median(&d["serving"][1], m, key)
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        plots.push((id, panel(title, subtitle, false, digits, &groups)?));
    }
    Ok(plots)
}
