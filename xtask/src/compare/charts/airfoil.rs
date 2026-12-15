//! Compare the selected recipe with the original, including every frequency
//! of each held-out setting. All calculations use the archived exports.
use super::{Group, generated, number, scaled_panel, signals};
use crate::compare::paired::{
    self,
    noise::{self, Sweeps, mean},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, fs, path::Path};

const NET: &str = "TabRivet";
const TREE: &str = "XGBoost";
const NAMES: [&str; 4] = ["Raw", "Logged", "Scaled", "Curve"];
const METRICS: [&str; 3] = ["rmse", "mae", "sweep_rmse"];

fn fits(data: &Value) -> Result<&[Value]> {
    Ok(data["fits"].as_array().context("missing airfoil fits")?)
}

fn selection(grid: &Value, paired: &Value, write: bool) -> Result<()> {
    let mut table = String::from(
        "| Inputs | Seed 42 | Seed 7 | Seed 123 | Mean RMSE ↓ | MAE ↓ | Equal-sweep RMSE ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut runs = String::from(
        "| Inputs · seed | Best / ran | Train s ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: |\n",
    );
    let mut best = (f64::INFINITY, 0);
    for (i, name) in NAMES.iter().enumerate() {
        let data = &grid["datasets"][i];
        let rmse = mean(data, NET, "validation", "rmse")?;
        if rmse < best.0 {
            best = (rmse, i);
        }
        write!(table, "| {name} |")?;
        for (j, fit) in fits(data)?.iter().enumerate() {
            let m = &fit[NET];
            if i < 2 {
                let repeated = &paired["datasets"][i]["fits"][j][NET];
                ensure!(
                    m["content_sha256"] == repeated["content_sha256"]
                        && m["scores"]["validation"] == repeated["scores"]["validation"],
                    "airfoil model changed after selection"
                );
            }
            write!(
                table,
                " {:.4} |",
                number(&m["scores"]["validation"]["rmse"])?
            )?;
            writeln!(
                runs,
                "| {name} · {} | {} / {} | {:.3} | {:.2} |",
                fit["seed"],
                m["epoch"],
                m["completed_epochs"],
                number(&m["train_wall_seconds"])?,
                number(&m["fit_peak_rss_bytes"])? / 1_048_576.
            )?;
        }
        for metric in METRICS {
            write!(table, " {:.4} |", mean(data, NET, "validation", metric)?)?;
        }
        writeln!(table)?;
    }
    ensure!(best.1 == 1, "unexpected validation winner");
    generated("design/airfoil-grid.md", &table, write)?;
    generated("design/airfoil-grid-costs.md", &runs, write)
}

fn summary(study: &Value, write: bool) -> Result<()> {
    let mut scores = String::from(
        "| Model · inputs | Val. RMSE ↓ | Test RMSE ↓ | Test MAE ↓ | Test equal-sweep RMSE ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut runs = String::from(
        "| Inputs · model · seed | Epoch or round | Wall s ↓ | Peak MiB ↓ | Model KiB ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut detail = String::from(
        "| Inputs · model · seed | Val. RMSE ↓ | MAE ↓ | Equal-sweep ↓ | Test RMSE ↓ | MAE ↓ | Equal-sweep ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (method, epoch, timer) in [
        (NET, "epoch", "train_wall_seconds"),
        (TREE, "rounds", "fit_and_export_wall_seconds"),
    ] {
        for (i, name) in NAMES[..2].iter().enumerate() {
            let data = &study["datasets"][i];
            write!(
                scores,
                "| {method} · {name} | {:.4} |",
                mean(data, method, "validation", "rmse")?
            )?;
            for metric in METRICS {
                write!(scores, " {:.4} |", mean(data, method, "test", metric)?)?;
            }
            writeln!(scores)?;
            for fit in fits(data)? {
                let label = format!("{name} · {method} · {}", fit["seed"]);
                let m = &fit[method];
                write!(detail, "| {label} |")?;
                for split in ["validation", "test"] {
                    for metric in METRICS {
                        write!(detail, " {:.4} |", number(&m["scores"][split][metric])?)?;
                    }
                }
                writeln!(detail)?;
                writeln!(
                    runs,
                    "| {label} | {} | {:.3} | {:.2} | {:.2} |",
                    m[epoch],
                    number(&m[timer])?,
                    number(&m["fit_peak_rss_bytes"])? / 1_048_576.,
                    number(&m["model_bytes"])? / 1024.
                )?;
            }
        }
    }
    generated("design/airfoil-means.md", &scores, write)?;
    generated("design/airfoil-scores.md", &detail, write)?;
    generated("design/airfoil-costs.md", &runs, write)
}

fn read(split: &str) -> Result<Sweeps> {
    Sweeps::read(&fs::read(format!("examples/airfoil/{split}.csv"))?, split)
}

// Pair the two recipes within seed. Only keep one copy of the trees:
// signals::load checked all three exports for exact equality.
fn predictions<'a>(p: &'a signals::Predictions, split: &str) -> [&'a [f64]; 4] {
    std::array::from_fn(|i| {
        let fit = p.networks.get(i).unwrap_or(&p.trees);
        fit.predictions[split].as_slice()
    })
}

fn viewer(validation: &Sweeps, models: &[signals::Predictions], write: bool) -> Result<String> {
    let raw = predictions(&models[0], "validation");
    let logged = predictions(&models[1], "validation");
    let mut data = vec![];
    for ids in &validation.groups {
        let r = &validation.rows[ids[0]];
        let mut rows = vec![];
        for &i in ids {
            let row = validation.rows[i];
            let mut point = vec![row[0], row[5]];
            for (a, b) in raw.iter().zip(logged) {
                point.extend([a[i], b[i]]);
            }
            rows.push(point);
        }
        data.push(json!({"angle":r[1], "chord":r[2], "speed":r[3], "thickness":r[4], "rows":rows}));
    }
    generated("design/airfoil.json", &format!("{}\n", json!(data)), write)?;
    let group = &validation.groups[14];
    let [_, angle, chord, speed, thickness, ..] = validation.rows[group[0]];
    let title = format!(
        "Sweep 15 · {angle}° · chord {chord} m · speed {speed} m/s · thickness {thickness} m"
    );
    let points: Vec<_> = group
        .iter()
        .map(|&i| {
            let r = validation.rows[i];
            [r[0], r[5], raw[0][i], logged[0][i]]
        })
        .collect();
    let (svg, plain) = lab::spectrum(&title, &points)?;
    generated("design/airfoil-sweep.txt", &plain, write)?;
    Ok(svg)
}

fn slices(models: &[signals::Predictions], write: bool) -> Result<String> {
    let train = read("train")?;
    let (lo, hi) = train
        .rows
        .iter()
        .fold((f64::INFINITY, 0_f64), |(lo, hi), row| {
            (lo.min(row[4]), hi.max(row[4]))
        });
    let mut table = String::from(
        "| Split · thickness | Sweeps | Rows | Net raw | Net logged | Trees raw | Trees logged |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut sensitivity = String::from(
        "| Split | Seed 42 | Seed 7 | Seed 123 | Mean | Leave-one-out Δ (dB) |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let validation = read("validation")?;
    let test = read("test")?;
    for (split, sweeps) in [("validation", &validation), ("test", &test)] {
        let [raw, logged] = [0, 1].map(|k| predictions(&models[k], split));
        let score = |ids: &[usize], pred: &[f64]| {
            (ids.iter()
                .map(|&i| (pred[i] - sweeps.rows[i][5]).powi(2))
                .sum::<f64>()
                / ids.len() as f64)
                .sqrt()
        };
        let net = |ids: &[usize], values: &[&[f64]; 4]| {
            values[..3].iter().map(|v| score(ids, v)).sum::<f64>() / 3.
        };
        for (inside, label) in [(true, "inside"), (false, "outside")] {
            let groups: Vec<_> = sweeps
                .groups
                .iter()
                .filter(|g| (lo..=hi).contains(&sweeps.rows[g[0]][4]) == inside)
                .collect();
            let ids: Vec<_> = groups.iter().flat_map(|g| g.iter().copied()).collect();
            ensure!(!ids.is_empty());
            writeln!(
                table,
                "| {split} · {label} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
                groups.len(),
                ids.len(),
                net(&ids, &raw),
                net(&ids, &logged),
                score(&ids, raw[3]),
                score(&ids, logged[3])
            )?;
        }
        // Omit one whole setting at a time from scoring, never from fitting.
        let mut wins = [0; 4];
        let mut deltas = vec![];
        for ids in &sweeps.groups {
            for i in 0..3 {
                wins[i] += usize::from(score(ids, logged[i]) < score(ids, raw[i]));
            }
            wins[3] += usize::from(net(ids, &logged) < net(ids, &raw));
            let rest: Vec<_> = (0..sweeps.rows.len())
                .filter(|i| !ids.contains(i))
                .collect();
            deltas.push(net(&rest, &logged) - net(&rest, &raw));
        }
        deltas.sort_by(f64::total_cmp);
        let [a, b, c, d] = wins;
        writeln!(
            sensitivity,
            "| {split} | {a} | {b} | {c} | {d} | {:+.3} to {:+.3} |",
            deltas[0],
            deltas[deltas.len() - 1]
        )?;
    }
    generated("design/airfoil-support.md", &table, write)?;
    generated("design/airfoil-wins.md", &sensitivity, write)?;
    viewer(&validation, models, write)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let grid = paired::verify(dir, noise::GRID, |_| Ok(()))?;
    let (study, models) = signals::load(dir, noise::PAIRED)?;
    selection(&grid, &study, write)?;
    summary(&study, write)?;
    let spectrum = slices(&models, write)?;
    let mut figures = vec![("airfoil-sweep", spectrum)];
    let mut panels = vec![];
    let mut limit = 0_f64;
    for (split, name, label) in [
        (
            "validation",
            "airfoil-validation",
            "Validation · 307 rows in 21 sweeps",
        ),
        ("test", "airfoil-test", "Test · 309 rows in 21 sweeps"),
    ] {
        let mut groups = vec![];
        for (k, title) in [
            "TabRivet · seed 42",
            "TabRivet · seed 7",
            "TabRivet · seed 123",
            "XGBoost · identical seeds",
        ]
        .into_iter()
        .enumerate()
        {
            let (i, method) = if k == 3 { (0, TREE) } else { (k, NET) };
            let mut group = Group {
                title,
                bars: vec![],
            };
            for (j, &design) in NAMES[..2].iter().enumerate() {
                let fit = &study["datasets"][j]["fits"][i][method];
                let value = number(&fit["scores"][split]["rmse"])?;
                limit = limit.max(value);
                group.bars.push((design, value));
            }
            groups.push(group);
        }
        panels.push((name, label, groups));
    }
    for (name, label, groups) in panels {
        figures.push((
            name,
            scaled_panel("RMSE (dB)", label, false, 3, &groups, limit)?,
        ));
    }
    Ok(figures)
}
