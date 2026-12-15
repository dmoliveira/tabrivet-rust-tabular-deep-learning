//! News Aggregator. Tables and figures share the same checked prediction trace.
use super::{Group, generated, grouped, number, panel, scaled_panel};
use crate::compare::{
    atlas::Timing,
    report::median,
    topics::{self, Fit, Study},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

const MODELS: [(&str, &str); 3] = [
    ("logistic", "Logistic"),
    ("relu32", "ReLU 32"),
    ("trees", "XGBoost"),
];
const SPLITS: [(&str, &str); 3] = [
    ("train", "Train"),
    ("validation", "Validation"),
    ("test", "Test"),
];
const DESKS: [&str; 4] = ["Business", "Entertainment", "Health", "Technology"];
const MIB: f64 = 1_048_576.;

fn peak(t: &Timing) -> Result<f64> {
    Ok(t.peak_rss_bytes.context("published News peak missing")? as f64 / MIB)
}

fn inputs(study: &Study, write: bool) -> Result<()> {
    let mut flow = String::from(
        "| Window | Raw | Earlier matches | Within-window copies | Kept | Stories kept |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut classes = String::from(
        "| Window | Business | Entertainment | Health | Technology | Largest story | Top ten share |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut storage = String::from(
        "| Window | Active cells | Median words | Empty rows | CSR MiB ↓ | Dense GiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut prep = String::from("| Process | Seconds ↓ | Peak MiB ↓ |\n| --- | ---: | ---: |\n");
    let mut timing = |label: &str, t: &Timing| {
        writeln!(
            prep,
            "| {label} | {:.3} | {:.2} |",
            t.wall_seconds,
            peak(t)?
        )?;
        Ok::<_, anyhow::Error>(())
    };
    timing("Prepare through June", &study.preparation[0])?;
    for (split, label) in SPLITS {
        let input = &study.inputs[split];
        let n = input.topics.iter().sum::<usize>();
        write!(flow, "| {label} |")?;
        for key in ["raw_rows", "blocked", "duplicates", "rows", "stories"] {
            write!(flow, " {} |", grouped(input.source[key].as_u64().unwrap()))?;
        }
        flow.push('\n');
        let sizes = &input.story_sizes;
        let top: usize = sizes.iter().rev().take(10).sum();
        write!(classes, "| {label} |")?;
        for &count in &input.topics {
            write!(classes, " {} |", grouped(count as u64))?;
        }
        writeln!(
            classes,
            " {} | {:.2}% |",
            sizes.last().unwrap(),
            100. * top as f64 / n as f64
        )?;
        let mut cumulative = 0;
        let middle = input
            .active_histogram
            .iter()
            .position(|&count| {
                cumulative += count;
                cumulative >= n.div_ceil(2)
            })
            .context("empty News histogram")?;
        let m = &input.matrix;
        writeln!(
            storage,
            "| {label} | {} | {middle} | {} | {:.2} | {:.2} |",
            grouped(m["nonzero"].as_u64().unwrap()),
            input.active_histogram[0],
            number(&m["sparse_bytes"])? / MIB,
            number(&m["dense_bytes"])? / MIB / 1024.
        )?;
        if split == "test" {
            timing("Prepare through August", &study.preparation[1])?;
        }
        timing(&format!("Encode · {label}"), &input.encoding)?;
    }
    generated("design/news-windows.md", &flow, write)?;
    generated("design/news-classes.md", &classes, write)?;
    generated("design/news-storage.md", &storage, write)?;
    generated("design/news-prep.md", &prep, write)
}

fn scores(study: &Study, write: bool) -> Result<()> {
    let mut detail = String::from(
        "| Model · seed | Best / ran | June loss ↓ | Test loss ↓ | Test accuracy ↑ | Test macro F1 ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut viewer =
        json!({"topics":DESKS, "seeds":[42,7,123], "models":MODELS.map(|x|x.1),"matrices":[]});
    for (split, _) in &SPLITS[1..] {
        let report = &study.scores[*split];
        let mut means = String::from(
            "| Model | Headline loss ↓ | Equal-story loss ↓ | Accuracy ↑ | Macro F1 ↑ |\n| --- | ---: | ---: | ---: | ---: |\n",
        );
        let mut rows = vec![];
        for (key, title) in [("prior", "Training prior")].into_iter().chain(MODELS) {
            let model = &report["models"][key];
            let m = if key == "prior" {
                &report["prior"]
            } else {
                let seeds = model["seeds"].as_array().unwrap();
                rows.push(seeds.iter().map(|s| &s["confusion"]).collect::<Vec<_>>());
                &model["mean"]
            };
            writeln!(
                means,
                "| {title} | {:.5} | {:.5} | {:.2}% | {:.5} |",
                number(&m["log_loss"])?,
                number(&m["story_log_loss"])?,
                number(&m["accuracy"])? * 100.,
                number(&m["macro_f1"])?
            )?;
        }
        let mut matrix = String::from(
            "| Actual ↓ / Predicted → | Business | Entertainment | Health | Technology |\n| --- | ---: | ---: | ---: | ---: |\n",
        );
        for (i, name) in DESKS.iter().enumerate() {
            write!(matrix, "| {name} |")?;
            for j in 0..4 {
                write!(matrix, " {} |", grouped(rows[0][0][i][j].as_u64().unwrap()))?;
            }
            matrix.push('\n');
        }
        viewer["matrices"].as_array_mut().unwrap().push(json!(rows));
        generated(&format!("design/news-{split}.md"), &means, write)?;
        generated(&format!("design/news-{split}-counts.md"), &matrix, write)?;
    }
    for (i, fit) in study.fits.iter().enumerate() {
        let (key, name) = MODELS[i / 3];
        let seed = |s: &str| &study.scores[s]["models"][key]["seeds"][i % 3];
        let t = seed("test");
        writeln!(
            detail,
            "| {name} · {} | {} / {} | {:.5} | {:.5} | {:.2}% | {:.5} |",
            fit.seed,
            fit.history["best_epoch"],
            fit.history["validation_loss"].as_array().unwrap().len(),
            number(&seed("validation")["log_loss"])?,
            number(&t["log_loss"])?,
            number(&t["accuracy"])? * 100.,
            number(&t["macro_f1"])?
        )?;
    }
    generated("design/news-seeds.md", &detail, write)?;
    generated("design/news.json", &format!("{viewer}\n"), write)
}

fn uncertainty(study: &Study, write: bool) -> Result<()> {
    let mut table = String::from(
        "| Candidate − reference | Headline Δ ↓ [95%] | Equal-story Δ ↓ [95%] | Stories better / tied / worse |\n| --- | ---: | ---: | ---: |\n",
    );
    for (i, j) in [(1, 0), (2, 0), (2, 1)] {
        let (a, candidate) = MODELS[i];
        let (b, reference) = MODELS[j];
        let p = &study.scores["test"]["paired"][format!("{a}-{b}")];
        write!(table, "| {candidate} − {reference} |")?;
        for key in ["log_loss", "story_log_loss"] {
            let interval = &p[key]["ci95"];
            write!(
                table,
                " {:+.4} [{:+.4}, {:+.4}] |",
                number(&p[key]["delta"])?,
                number(&interval[0])?,
                number(&interval[1])?
            )?;
        }
        writeln!(table, " {} / {} / {} |", p["wins"], p["ties"], p["losses"])?;
    }
    generated("design/news-paired.md", &table, write)
}

fn costs(study: &Study, write: bool) -> Result<()> {
    let mut table = String::from(
        "| Model · seed | Fit s ↓ | Peak MiB ↓ | Test ms ↓ | Peak MiB ↓ | File bytes ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (i, f) in study.fits.iter().enumerate() {
        let test = &f.exports["test"].process;
        writeln!(
            table,
            "| {} · {} | {:.3} | {:.2} | {:.2} | {:.2} | {} |",
            MODELS[i / 3].1,
            f.seed,
            f.process.wall_seconds,
            peak(&f.process)?,
            1000. * test.wall_seconds,
            peak(test)?,
            grouped(f.model_bytes)
        )?;
    }
    generated("design/news-costs.md", &table, write)
}

fn quality(s: &Study, metric: &str) -> Result<Vec<Group>> {
    let mut groups = vec![];
    for (split, title) in [
        ("validation", "June · 67,257 headlines"),
        ("test", "July–August · 80,508 headlines"),
    ] {
        let r = &s.scores[split];
        let mut bars = vec![("Prior", number(&r["prior"][metric])?)];
        for (key, name) in MODELS {
            bars.push((name, number(&r["models"][key]["mean"][metric])?));
        }
        groups.push(Group { title, bars });
    }
    Ok(groups)
}

fn medians(
    study: &Study,
    title: &'static str,
    measure: impl Fn(&Fit) -> Result<f64>,
) -> Result<Group> {
    let mut bars = vec![];
    for (fits, (_, name)) in study.fits.as_chunks::<3>().0.iter().zip(MODELS) {
        let mut values = fits.iter().map(&measure).collect::<Result<Vec<_>>>()?;
        bars.push((name, median(&mut values)));
    }
    Ok(Group { title, bars })
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = topics::verified(dir)?;
    ensure!(study.fits.len() == 9 && study.scores.contains_key("test"));
    inputs(&study, write)?;
    scores(&study, write)?;
    uncertainty(&study, write)?;
    costs(&study, write)?;
    let quality_note = "News · mean of three seed scores";
    let cost_note = "News · median of three processes per model";
    Ok(vec![
        (
            "news-loss",
            panel(
                "Log loss (nats)",
                quality_note,
                false,
                4,
                &quality(&study, "log_loss")?,
            )?,
        ),
        (
            "news-accuracy",
            scaled_panel(
                "Accuracy",
                quality_note,
                true,
                4,
                &quality(&study, "accuracy")?,
                1.,
            )?,
        ),
        (
            "news-fit",
            panel(
                "Fit time (s)",
                cost_note,
                false,
                2,
                &[medians(&study, "Read, train, select and save", |f| {
                    Ok(f.process.wall_seconds)
                })?],
            )?,
        ),
        (
            "news-ram",
            panel(
                "Peak RAM (MiB)",
                cost_note,
                false,
                2,
                &[
                    medians(&study, "Fit", |f| peak(&f.process))?,
                    medians(&study, "Reload and export test", |f| {
                        peak(&f.exports["test"].process)
                    })?,
                ],
            )?,
        ),
        (
            "news-export",
            panel(
                "Export time (ms)",
                cost_note,
                false,
                2,
                &[medians(
                    &study,
                    "Reload, predict and write 80,508 rows",
                    |f| Ok(f.exports["test"].process.wall_seconds * 1000.),
                )?],
            )?,
        ),
    ])
}
