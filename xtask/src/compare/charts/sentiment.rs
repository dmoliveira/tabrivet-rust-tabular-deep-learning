//! Sentiment transfer. Keep the validation choice fixed across both tests.
use super::{Group, generated, grouped, number, scaled_panel};
use crate::compare::{
    atlas::Timing,
    report::median,
    sentiment::{self, Study},
    text::Fit,
};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fmt::Write, path::Path};

const MODELS: [(&str, &str); 3] = [
    ("logistic", "Logistic"),
    ("relu32", "ReLU 32"),
    ("trees", "XGBoost"),
];
const ENCODINGS: [(&str, &str); 2] = [("words", "Words"), ("triples", "Words + triples")];
const SPLITS: [(&str, &str); 4] = [
    ("train", "Train"),
    ("validation", "Validation"),
    ("source_test", "Familiar test"),
    ("target_test", "Yelp test"),
];
const MIB: f64 = 1_048_576.;

fn peak(t: &Timing) -> Result<f64> {
    Ok(t.peak_rss_bytes.context("missing sentiment peak RSS")? as f64 / MIB)
}

fn counts(table: &mut String, split: &str, site: &str, source: &Value) -> Result<()> {
    write!(table, "| {split} | {site} |")?;
    for key in [
        "raw_rows",
        "blocked",
        "rows",
        "negative",
        "positive",
        "distinct_bags",
    ] {
        write!(
            table,
            " {} |",
            grouped(source[key].as_u64().context("missing site count")?)
        )?;
    }
    table.push('\n');
    Ok(())
}

// Zero-based ranks: even splits can have distinct middle values.
fn active_median(histogram: &[usize], rows: usize) -> Result<f64> {
    let at = |rank: usize| {
        let mut seen = 0;
        histogram
            .iter()
            .position(|&n| {
                seen += n;
                seen > rank
            })
            .context("incomplete active-column histogram")
    };
    Ok((at((rows - 1) / 2)? + at(rows / 2)?) as f64 / 2.)
}

fn inputs(s: &Study, write: bool) -> Result<()> {
    let mut classes = String::from(
        "| Split | Site | Raw | Excluded | Kept | Negative | Positive | Distinct bags |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut coverage = String::from(
        "| Split | Known / total word tokens | Coverage ↑ | No known word | Still empty with triples |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut storage = String::from(
        "| Split | Inputs | Columns | Active cells | Median active per row | CSR KiB ↓ | Dense KiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut prep = String::from("| Process | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: |\n");
    let mut timing = |label: &str, t: &Timing| -> Result<()> {
        writeln!(
            prep,
            "| {label} | {:.2} | {:.2} |",
            t.wall_seconds * 1000.,
            peak(t)?
        )?;
        Ok(())
    };
    timing("Prepare train and validation", &s.preparation[0])?;
    for (split, label) in SPLITS {
        let input = &s.inputs[split];
        let src = &input.source;
        if split == "target_test" {
            counts(&mut classes, label, "Yelp", src)?;
        } else {
            counts(&mut classes, label, "Both", src)?;
            for (key, site) in [("amazon", "Amazon"), ("imdb", "IMDb")] {
                counts(&mut classes, label, site, &src["domains"][key])?;
            }
        }
        let words = &input.encodings[0];
        ensure!(words.tokens > 0, "no word tokens in {split}");
        writeln!(
            coverage,
            "| {label} | {} / {} | {:.2}% | {} | {} |",
            grouped(words.known_tokens as u64),
            grouped(words.tokens as u64),
            100. * words.known_tokens as f64 / words.tokens as f64,
            words.without_words,
            input.encodings[1].active_histogram[0]
        )?;
        if split == "source_test" {
            timing("Prepare all splits", &s.preparation[1])?;
        }
        for ((_, encoding), e) in ENCODINGS.into_iter().zip(&input.encodings) {
            let m = &e.matrix;
            writeln!(
                storage,
                "| {label} | {encoding} | {} | {} | {} | {:.2} | {:.2} |",
                grouped(m["columns"].as_u64().context("missing columns")?),
                grouped(m["nonzero"].as_u64().context("missing active cells")?),
                active_median(&e.active_histogram, input.rows)?,
                number(&m["sparse_bytes"])? / 1024.,
                number(&m["dense_bytes"])? / 1024.
            )?;
            timing(&format!("Encode · {label} · {encoding}"), &e.process)?;
        }
    }
    generated("design/sentiment-classes.md", &classes, write)?;
    generated("design/sentiment-coverage.md", &coverage, write)?;
    generated("design/sentiment-storage.md", &storage, write)?;
    generated("design/sentiment-prep.md", &prep, write)
}

fn metrics(table: &mut String, m: &Value) -> Result<()> {
    writeln!(
        table,
        " {:.5} | {:.5} | {:.2}% | {:.5} |",
        number(&m["log_loss"])?,
        number(&m["bag_log_loss"])?,
        100. * number(&m["accuracy"])?,
        number(&m["macro_f1"])?
    )?;
    Ok(())
}

fn selection(s: &Study, fit: &Fit, name: &str, encoding: &str, write: bool) -> Result<()> {
    ensure!(fit.seed == 42);
    let step = if fit.method == "trees" {
        "round"
    } else {
        "epoch"
    };
    let mut choice = String::new();
    writeln!(
        choice,
        "**Validation choice: {name} · {encoding}.** Seed {} · selected {step} {} of {} · {} bytes.\n",
        fit.seed,
        fit.history["best_epoch"],
        fit.history["validation_loss"]
            .as_array()
            .context("missing history")?
            .len(),
        grouped(fit.model_bytes)
    )?;
    choice.push_str("| Split | Log loss ↓ | Equal-bag loss ↓ | Accuracy ↑ | Macro F1 ↑ |\n| --- | ---: | ---: | ---: | ---: |\n");
    for &(split, title) in &SPLITS[1..] {
        write!(choice, "| {title} |")?;
        metrics(
            &mut choice,
            &s.scores[split]["models"][&s.selected]["seeds"][0],
        )?;
    }
    generated("design/sentiment-selection.md", &choice, write)
}

fn scores(s: &Study, write: bool) -> Result<()> {
    for (split, file) in [
        ("validation", "validation"),
        ("source_test", "familiar"),
        ("target_test", "yelp"),
    ] {
        let r = &s.scores[split];
        let mut table = String::from(
            "| Model | Inputs | Log loss ↓ | Equal-bag loss ↓ | Accuracy ↑ | Macro F1 ↑ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
        );
        table.push_str("| Training prior | — |");
        metrics(&mut table, &r["prior"])?;
        for (i, (key, name)) in MODELS.into_iter().enumerate() {
            for (enc, encoding) in ENCODINGS {
                let id = format!("{enc}/{key}");
                if split == "validation" && id == s.selected {
                    selection(s, &s.fits[enc][3 * i], name, encoding, write)?;
                }
                let mark = if id == s.selected { "**" } else { "" };
                write!(table, "| {mark}{name}{mark} | {mark}{encoding}{mark} |")?;
                metrics(&mut table, &r["models"][&id]["mean"])?;
            }
        }
        generated(&format!("design/sentiment-{file}.md"), &table, write)?;
    }
    Ok(())
}

fn paired(s: &Study, write: bool) -> Result<()> {
    let mut table = String::from(
        "| Split | Model | Sentence Δ ↓ [95%] | Favors | Equal-bag Δ ↓ [95%] | Bags better / tied / worse |\n| --- | --- | ---: | --- | ---: | ---: |\n",
    );
    for &(split, label) in &SPLITS[1..] {
        for (key, name) in MODELS {
            let p = &s.scores[split]["paired"][key];
            write!(table, "| {label} | {name} |")?;
            for metric in ["log_loss", "bag_log_loss"] {
                let loss = &p[metric];
                let delta = number(&loss["delta"])?;
                let lo = number(&loss["ci95"][0])?;
                let hi = number(&loss["ci95"][1])?;
                write!(table, " {delta:+.4} [{lo:+.4}, {hi:+.4}] |")?;
                if metric == "log_loss" {
                    let direction = if hi < 0. {
                        "Words + triples"
                    } else if lo > 0. {
                        "Words"
                    } else {
                        "Includes zero"
                    };
                    write!(table, " {direction} |")?;
                }
            }
            writeln!(table, " {} / {} / {} |", p["wins"], p["ties"], p["losses"])?;
        }
    }
    generated("design/sentiment-paired.md", &table, write)
}

fn quality(s: &Study, metric: &str, scale: f64) -> Result<Vec<Group>> {
    let mut groups = vec![];
    for (split, titles) in [
        (
            "validation",
            ["Validation · Words", "Validation · Words + triples"],
        ),
        (
            "source_test",
            ["Familiar test · Words", "Familiar test · Words + triples"],
        ),
        (
            "target_test",
            ["Yelp test · Words", "Yelp test · Words + triples"],
        ),
    ] {
        for ((enc, _), title) in ENCODINGS.into_iter().zip(titles) {
            let mut bars = vec![];
            for (key, name) in MODELS {
                let m = &s.scores[split]["models"][format!("{enc}/{key}")]["mean"];
                bars.push((name, number(&m[metric])? * scale));
            }
            groups.push(Group { title, bars });
        }
    }
    Ok(groups)
}

struct Cost {
    fit_ms: f64,
    fit_peak: f64,
    export_ms: f64,
    export_peak: f64,
    bytes: u64,
}

fn costs(s: &Study, write: bool) -> Result<Vec<Vec<Cost>>> {
    let mut table = String::from(
        "| Model | Inputs | Fit ms ↓ | Fit MiB ↓ | Yelp ms ↓ | Yelp MiB ↓ | Model bytes ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut rows = vec![];
    for (enc, encoding) in ENCODINGS {
        let mut costs = vec![];
        for (fits, (_, name)) in s.fits[enc].as_chunks::<3>().0.iter().zip(MODELS) {
            let middle = |measure: fn(&Fit) -> Result<f64>| -> Result<f64> {
                let mut values = fits.iter().map(measure).collect::<Result<Vec<_>>>()?;
                Ok(median(&mut values))
            };
            let c = Cost {
                fit_ms: middle(|f| Ok(f.process.wall_seconds * 1000.))?,
                fit_peak: middle(|f| peak(&f.process))?,
                export_ms: middle(|f| Ok(f.exports["target_test"].process.wall_seconds * 1000.))?,
                export_peak: middle(|f| peak(&f.exports["target_test"].process))?,
                bytes: middle(|f| Ok(f.model_bytes as f64))? as u64,
            };
            writeln!(
                table,
                "| {name} | {encoding} | {:.2} | {:.2} | {:.2} | {:.2} | {} |",
                c.fit_ms,
                c.fit_peak,
                c.export_ms,
                c.export_peak,
                grouped(c.bytes)
            )?;
            costs.push(c);
        }
        rows.push(costs);
    }
    generated("design/sentiment-costs.md", &table, write)?;
    Ok(rows)
}

fn chart(
    title: &str,
    note: &str,
    higher: bool,
    digits: usize,
    groups: &[Group],
    minimum: f64,
) -> Result<String> {
    let end = groups
        .iter()
        .flat_map(|g| &g.bars)
        .map(|b| b.1)
        .fold(minimum, f64::max)
        .ceil();
    scaled_panel(
        title,
        &format!("{note} · scale 0–{end}"),
        higher,
        digits,
        groups,
        end,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (study, explorer) = sentiment::verified(dir)?;
    let s = &study;
    ensure!(
        s.scores.contains_key("target_test") && s.fits["words"].len() == 9,
        "published sentiment figures require both tests and all six designs"
    );
    inputs(s, write)?;
    scores(s, write)?;
    paired(s, write)?;
    generated("design/sentiment.json", &format!("{explorer}\n"), write)?;

    let costs = costs(s, write)?;
    let groups = |titles: [&'static str; 2], measure: fn(&Cost) -> f64| {
        titles
            .into_iter()
            .zip(&costs)
            .map(|(title, row)| Group {
                title,
                bars: MODELS
                    .into_iter()
                    .zip(row)
                    .map(|((_, name), c)| (name, measure(c)))
                    .collect(),
            })
            .collect::<Vec<_>>()
    };
    let titles = ENCODINGS.map(|(_, title)| title);
    let mut ram = groups(["Fit · Words", "Fit · Words + triples"], |c| c.fit_peak);
    ram.extend(groups(
        ["Yelp export · Words", "Yelp export · Words + triples"],
        |c| c.export_peak,
    ));
    let rows = grouped(s.inputs["target_test"].rows as u64);
    let cost_panel = |title: &str, note: &str, data: &[Group]| {
        chart(title, &format!("{note} · median of 3"), false, 2, data, 0.)
    };
    Ok(vec![
        (
            "sentiment-loss",
            chart(
                "Log loss (nats)",
                "Mean of 3 seed scores",
                false,
                4,
                &quality(s, "log_loss", 1.)?,
                1.,
            )?,
        ),
        (
            "sentiment-accuracy",
            chart(
                "Accuracy (%)",
                "Mean of 3 seed scores",
                true,
                2,
                &quality(s, "accuracy", 100.)?,
                100.,
            )?,
        ),
        (
            "sentiment-fit",
            cost_panel(
                "Fit time (ms)",
                "Train and save",
                &groups(titles, |c| c.fit_ms),
            )?,
        ),
        (
            "sentiment-export",
            cost_panel(
                "Export time (ms)",
                &format!("Yelp · {rows} rows"),
                &groups(titles, |c| c.export_ms),
            )?,
        ),
        (
            "sentiment-ram",
            cost_panel("Peak RAM (MiB)", "Process RSS", &ram)?,
        ),
        (
            "sentiment-size",
            cost_panel(
                "Model size (KiB)",
                "Saved file",
                &groups(titles, |c| c.bytes as f64 / 1024.),
            )?,
        ),
    ])
}
