//! One record per supervised table; alternate objectives share the split profile.
use super::{Group, generated, number, panel};
use crate::compare::atlas::{self, Evaluation, Fit, Timing};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

struct Chapter {
    slug: &'static str,
    title: &'static str,
    // Folder, section heading, short labels in recipe order.
    entries: &'static [(&'static str, &'static str, &'static [&'static str])],
}

const CHAPTERS: [Chapter; 3] = [
    Chapter {
        slug: "classes",
        title: "Classification and alerts",
        entries: &[
            ("iris", "Iris", &["Iris · 3", "Iris · 2"]),
            ("wine", "Wine", &["Wine"]),
            ("digits", "Digits", &["Digits"]),
            ("letters", "Letters", &["Letters"]),
            ("motion", "Phone activities", &["Phone"]),
            ("spam", "Spambase", &["Spam"]),
            ("bank", "Bank Marketing", &["Calls"]),
            ("banknote", "Banknotes", &["Banknotes"]),
            ("maintenance", "Machine failures", &["Failures"]),
            ("msnbc", "MSNBC clicks", &["MSNBC"]),
        ],
    },
    Chapter {
        slug: "numbers",
        title: "Forecasts, counts and percentiles",
        entries: &[
            ("energy", "Appliance energy", &["Energy"]),
            ("mpg", "Auto MPG", &["MPG", "MPG · p90"]),
            (
                "abalone",
                "Abalone",
                &["Rings", "Rings · p10", "Rings · p90"],
            ),
            ("bikes", "Daily bikes", &["Daily"]),
            ("hourly-bike", "Hourly bikes", &["Hourly"]),
        ],
    },
    Chapter {
        slug: "ranking",
        title: "Ranking and recommendations",
        entries: &[
            ("cars", "Car options", &["Car class", "Car rank"]),
            ("restaurants", "Restaurants", &["Diners"]),
            ("shelf", "Books", &["Books"]),
            ("retail", "Online Retail", &["Retail"]),
            ("msweb", "Microsoft Web", &["Web", "Web votes"]),
        ],
    },
];

fn count(value: &Value) -> Result<String> {
    let n = value.as_u64().context("missing count")?;
    Ok(if n >= 1_000_000 {
        format!("{},{:03},{:03}", n / 1_000_000, n / 1000 % 1000, n % 1000)
    } else if n >= 1000 {
        format!("{},{:03}", n / 1000, n % 1000)
    } else {
        n.to_string()
    })
}

fn mib(t: &Timing) -> Result<f64> {
    Ok(t.peak_rss_bytes.context("missing archived RSS")? as f64 / 1_048_576.)
}

fn splits(fit: &Fit) -> Result<[(&'static str, &Evaluation); 2]> {
    Ok([
        ("Validation", &fit.validation),
        ("Test", fit.test.as_ref().context("missing test split")?),
    ])
}

fn profile(md: &mut String, fits: &[Fit]) -> Result<()> {
    let first = &fits[0];
    let sample = fits
        .iter()
        .find(|f| f.schema["task"] == "ranking")
        .unwrap_or(first);
    let width = |f: &Fit| {
        ["features", "categorical"].map(|key| f.schema[key].as_array().map_or(0, Vec::len))
    };
    let [numeric, categorical] = width(sample);
    for fit in fits {
        ensure!(
            width(fit) == [numeric, categorical] && fit.channels == sample.channels,
            "different designs: {}",
            fit.dataset
        );
        for (left, right) in std::iter::once((&fit.train, &sample.train)).chain(
            splits(fit)?
                .into_iter()
                .zip(splits(sample)?)
                .map(|((_, a), (_, b))| (&a.profile, &b.profile)),
        ) {
            ensure!(
                left["data"]["sha256"] == right["data"]["sha256"]
                    && left["missing_inputs"] == right["missing_inputs"]
            );
        }
    }
    writeln!(
        md,
        "**Inputs:** {numeric} numeric + {categorical} categorical → **{} fitted channels**.\n",
        sample.channels
    )?;
    let ranking = sample.train["queries"].is_object();
    let labels = sample.train["target"]["counts"].as_array();
    let (head, align) = if ranking {
        (
            "Queries | With gain | Rows/query | Positive rows",
            "---: | ---: | ---: | ---:",
        )
    } else if labels.is_some_and(|a| a.len() <= 6) {
        ("Label counts · ID 0 first", "---")
    } else if labels.is_some() {
        (
            "Classes | Smallest class | Largest class",
            "---: | ---: | ---:",
        )
    } else {
        ("Mean | SD | Min | Max", "---: | ---: | ---: | ---:")
    };
    writeln!(
        md,
        "| Split | Rows | Missing | {head} |\n| --- | ---: | ---: | {align} |"
    )?;
    for (label, p) in std::iter::once(("Train", &sample.train))
        .chain(splits(sample)?.map(|(name, e)| (name, &e.profile)))
    {
        let y = &p["target"];
        write!(
            md,
            "| {label} | {} | {} |",
            count(&p["data"]["rows"])?,
            count(&p["missing_inputs"])?
        )?;
        if ranking {
            let q = &p["queries"];
            let (a, b) = (count(&q["min_rows"])?, count(&q["max_rows"])?);
            let range = if a == b { a } else { format!("{a}–{b}") };
            let positive = p["data"]["rows"]
                .as_u64()
                .context("missing rows")?
                .checked_sub(y["counts"][0].as_u64().context("missing negatives")?)
                .context("too many negatives")?;
            writeln!(
                md,
                " {} | {} | {range} | {} |",
                count(&p["data"]["groups"])?,
                count(&q["evaluated"])?,
                count(&json!(positive))?
            )?;
        } else if let Some(ns) = y["counts"].as_array() {
            if ns.len() <= 6 {
                writeln!(
                    md,
                    " {} |",
                    ns.iter()
                        .map(count)
                        .collect::<Result<Vec<_>>>()?
                        .join(" / ")
                )?;
            } else {
                let mut sizes = ns.clone();
                sizes.sort_unstable_by_key(Value::as_u64);
                writeln!(
                    md,
                    " {} | {} | {} |",
                    sizes.len(),
                    count(&sizes[0])?,
                    count(&sizes[sizes.len() - 1])?
                )?;
            }
        } else {
            let s = &y["numeric"];
            writeln!(
                md,
                " {:.2} | {:.2} | {:.2} | {:.2} |",
                number(&s["mean"])?,
                number(&s["std"])?,
                number(&s["min"])?,
                number(&s["max"])?
            )?;
        }
    }
    Ok(())
}

fn reference(f: &Fit) -> Result<String> {
    let r = &f.validation.reference;
    Ok(match r["kind"].as_str() {
        Some("class_prior") => "Class prior".to_owned(),
        Some("mean" | "poisson_mean") => format!("Mean {:.2}", number(&r["prediction"])?),
        Some("nearest_rank") => format!(
            "P{:.0} · {:.2}",
            100. * number(&r["quantile"])?,
            number(&r["prediction"])?
        ),
        Some("random_order") => "Random order".to_owned(),
        _ => anyhow::bail!("unknown reference"),
    })
}

fn scores(md: &mut String, f: &Fit, title: &str, href: &str) -> Result<Value> {
    let (key, metric, higher) = f.metric()?;
    let unit = match f.dataset.as_str() {
        "energy" => "Wh",
        "mpg" => "mpg",
        "abalone" => "rings",
        "hourly-bike" => "rentals/hour",
        _ => "",
    };
    let reference = reference(f)?;
    let name = if f.dataset == "hourly-bike" {
        format!("`{}`", f.recipe)
    } else {
        format!(
            "[`{}`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/{}/{})",
            f.recipe, f.dataset, f.recipe
        )
    };
    let target = f.schema["target"].as_str().context("missing target")?;
    writeln!(
        md,
        "\n{name} · `{target}` · trained **{:.3} s · {:.2} MiB** · best epoch **{}** of {} completed.\n",
        f.training.wall_seconds,
        mib(&f.training)?,
        f.best_epoch,
        f.completed_epochs
    )?;
    let extras: &[(&str, &str)] = match key {
        "log_loss" => &[("accuracy", "Accuracy ↑"), ("macro_f1", "Macro F1 ↑")],
        "rmse" => &[("mae", "MAE ↓"), ("r2", "R² ↑")],
        "pinball" => &[("coverage", "At or below ◎")],
        "mean_deviance" => &[("mae", "MAE ↓"), ("rmse", "RMSE ↓")],
        "ndcg_at_10" => &[("mrr_at_10", "MRR@10 ↑")],
        _ => anyhow::bail!("unknown metric"),
    };
    let digits = if matches!(key, "rmse" | "mean_deviance") {
        2
    } else {
        5
    };
    write!(md, "| {metric} | {reference} | TabRivet |")?;
    for (_, label) in extras {
        write!(md, " {label} |")?;
    }
    writeln!(
        md,
        "\n| --- | ---: | ---: |{}",
        " ---: |".repeat(extras.len())
    )?;
    let mut results = vec![];
    for (label, e) in splits(f)? {
        let (base, score) = (number(&e.reference[key])?, number(&e.metrics[key])?);
        write!(md, "| {label} | {base:.digits$} | **{score:.digits$}** |")?;
        for &(field, _) in extras {
            let v = number(&e.metrics[field])?;
            match field {
                "accuracy" | "coverage" => write!(md, " {:.2}% |", 100. * v)?,
                "mae" | "rmse" => write!(md, " {v:.2} |")?,
                _ => write!(md, " {v:.4} |")?,
            }
        }
        writeln!(md)?;
        results.push(
            json!({"rows":e.profile["data"]["rows"], "missing":e.profile["missing_inputs"],
            "groups":e.profile["data"]["groups"], "with_gain":e.profile["queries"]["evaluated"],
            "base":base, "score":score, "evaluate":e.evaluate}),
        );
    }
    Ok(
        json!({"title":title, "href":href, "config":format!("{}/{}",f.dataset,f.recipe), "unit":unit,
        "metric":metric, "higher":higher, "digits":digits, "reference":reference,
        "rows":f.train["data"]["rows"], "channels":f.channels, "training":f.training, "splits":results}),
    )
}

fn details(md: &mut String, fits: &[Fit]) -> Result<()> {
    writeln!(
        md,
        "\n<details>\n<summary>Settings, evaluation time and peak RAM</summary>\n"
    )?;
    for f in fits {
        let s = &f.settings;
        let dropout = s["dropout"]
            .as_f64()
            .map_or_else(String::new, |p| format!(" · dropout {p}"));
        writeln!(
            md,
            "**{}** · seed {} · width {} · blocks {} · batch {} · shuffle batches {} · learning rate {}{dropout} · epoch limit {} · patience {} · CPU threads {}.\n",
            f.recipe,
            s["seed"],
            f.model["width"],
            f.model["blocks"],
            s["batch_size"],
            s["shuffle_batches"],
            s["learning_rate"],
            s["epochs"],
            s["patience"],
            s["threads"]
        )?;
        writeln!(
            md,
            "| Process | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: |"
        )?;
        for (name, e) in splits(f)? {
            for (op, timing) in [("reference", &e.scan), ("evaluate", &e.evaluate)] {
                writeln!(
                    md,
                    "| {name} · {op} | {:.2} | {:.2} |",
                    timing.wall_seconds * 1000.,
                    mib(timing)?
                )?;
            }
        }
        writeln!(md)?;
    }
    writeln!(
        md,
        "`cargo xtask atlas --archive --only {}`\n\n</details>",
        fits[0].dataset
    )?;
    Ok(())
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let records = atlas::verify(data, true)?;
    let mut pending = &records[..];
    let mut viewer = vec![];
    let mut index = String::new();
    let mut pages = String::new();
    let mut times = vec![];
    let mut peaks = vec![];
    for chapter in CHAPTERS {
        let group = || Group {
            title: chapter.title,
            bars: vec![],
        };
        let (mut wall, mut ram) = (group(), group());
        writeln!(
            index,
            "### {}\n\n| Dataset | Train | Validation | Test | Fits |\n| --- | ---: | ---: | ---: | ---: |",
            chapter.title
        )?;
        for &(key, title, labels) in chapter.entries {
            let (fits, rest) = pending
                .split_at_checked(labels.len())
                .context("missing atlas record")?;
            pending = rest;
            ensure!(
                fits.iter().all(|f| f.dataset == key),
                "incorrect dataset order"
            );
            let slug = title.to_lowercase().replace(' ', "-");
            let href = format!("atlas-{}.html#{slug}", chapter.slug);
            let first = &fits[0];
            let rows = splits(first)?.map(|(_, e)| &e.profile["data"]["rows"]);
            writeln!(
                index,
                "| [{title}]({href}) | {} | {} | {} | {} |",
                count(&first.train["data"]["rows"])?,
                count(rows[0])?,
                count(rows[1])?,
                fits.len()
            )?;
            writeln!(pages, "<!-- ANCHOR: {key} -->")?;
            profile(&mut pages, fits)?;
            for (f, &label) in fits.iter().zip(labels) {
                wall.bars.push((label, f.training.wall_seconds));
                ram.bars.push((label, mib(&f.training)?));
                viewer.push(scores(&mut pages, f, title, &href)?);
            }
            details(&mut pages, fits)?;
            writeln!(pages, "<!-- ANCHOR_END: {key} -->\n")?;
        }
        writeln!(index)?;
        times.push(wall);
        peaks.push(ram);
    }
    ensure!(pending.is_empty());
    index.pop();
    pages.pop();
    generated("design/atlas-index.md", &index, write)?;
    generated("design/atlas-records.md", &pages, write)?;
    generated("design/atlas.json", &format!("{}\n", json!(viewer)), write)?;
    let scope = "One CPU process per fit · Apple M5 Pro";
    Ok(vec![
        (
            "atlas-time",
            panel("Train wall time (s)", scope, false, 3, &times)?,
        ),
        (
            "atlas-ram",
            panel("Peak RAM (MiB)", scope, false, 2, &peaks)?,
        ),
    ])
}
