//! One trace per fit supplies the queue viewer, frozen cutoffs and error slices.
use super::{
    Group, generated, labeled_panel, panel, scaled_panel,
    signals::{self, Predictions},
};
use crate::compare::{
    fixtures,
    paired::{REVIEW, Trace, binary::Budget, grid, verify},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, fs, path::Path};

const SPLITS: [(&str, &str); 2] = [("validation", "Validation"), ("test", "Test")];
const MODELS: [&str; 4] = ["Seed 42", "Seed 7", "Seed 123", "XGBoost"];

fn models(p: &Predictions) -> [&Trace; 4] {
    [&p.networks[0], &p.networks[1], &p.networks[2], &p.trees]
}

fn rows<'a>(trace: &'a Trace, split: &str) -> &'a [[f64; 3]] {
    // Output width and row count were checked by paired::verify.
    trace.predictions[split].as_chunks().0
}

fn labels(name: &str, split: &str) -> Result<Vec<f32>> {
    let bytes = fs::read(format!("examples/{name}/{split}.csv"))?;
    fixtures::labels(&bytes, if name == "spam" { "spam" } else { "subscribed" })
}

fn selection(name: &str, study: &Value, paired: &Value, write: bool) -> Result<()> {
    let entries = grid::leaderboard(study, name)?;
    let chosen = entries[0].data;
    ensure!(entries[0].recipe == "classifier.yaml" && chosen["profile"] == paired["profile"]);
    for i in 0..3 {
        let a = &chosen["fits"][i]["TabRivet"];
        let b = &paired["fits"][i]["TabRivet"];
        ensure!(
            a["content_sha256"] == b["content_sha256"]
                && a["scores"]["validation"] == b["scores"]["validation"],
            "{name}: model differs from the validation search"
        );
    }
    let mut table = String::from(
        "| Design | Channels | Log loss ↓ | AP ↑ | Accuracy ↑ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    for row in entries {
        let label = match (name, row.recipe) {
            ("spam", "classifier.yaml") => "**48 · 10% dropout**",
            ("spam", "drop05.yaml") => "48 · 5% dropout",
            ("spam", "full.yaml") => "48 · no dropout",
            ("spam", "wide.yaml") => "96 · no dropout",
            ("spam", "narrow.yaml") => "24 · no dropout",
            ("spam", "restricted.yaml") => "48 · omit 13 words",
            ("bank", "classifier.yaml") => "**Core**",
            ("bank", "flag.yaml") => "Core + flag",
            ("bank", "days.yaml") => "Core + flag and days",
            ("bank", "calendar.yaml") => "Core + calendar",
            ("bank", "flag-calendar.yaml") => "Core + calendar and flag",
            ("bank", "days-calendar.yaml") => "Core + calendar, flag and days",
            _ => anyhow::bail!("missing design label"),
        };
        writeln!(
            table,
            "| {label} | {} | {:.6} | {:.6} | {:.2}% |",
            row.data["features"],
            row.mean_loss,
            row.mean_ap,
            row.mean_accuracy * 100.
        )?;
    }
    generated(&format!("design/{name}-selection.md"), &table, write)
}

fn hits(b: &Budget) -> String {
    if b.min == b.max {
        b.min.to_string()
    } else {
        format!("{:.2} ({}–{})", b.mean, b.min, b.max)
    }
}

fn budgets(name: &str, p: &Predictions, write: bool) -> Result<String> {
    let mut table = String::from(
        "| Split | Budget | Places | Random | Seed 42 | XGBoost | Seed 42 precision ↑ | Seed 42 recall ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut groups = vec![];
    for (split, title) in SPLITS {
        let net = &p.networks[0].review[split];
        let tree = &p.trees.review[split];
        let mut bars = Vec::new();
        for (percent, label) in [
            (1, "1%"),
            (5, "5%"),
            (10, "10%"),
            (20, "20%"),
            (50, "50%"),
            (100, "100%"),
        ] {
            let b = &net.budgets[percent - 1];
            let t = &tree.budgets[percent - 1];
            let random = b.reviewed as f64 * net.positives as f64 / net.rows as f64;
            let precision = 100. * b.mean / b.reviewed as f64;
            let recall = 100. * b.mean / net.positives as f64;
            writeln!(
                table,
                "| {title} | {label} | {} | {random:.2} | {} | {} | {precision:.2}% | {recall:.2}% |",
                b.reviewed,
                hits(b),
                hits(t)
            )?;
            bars.push((label, recall));
        }
        groups.push(Group { title, bars });
    }
    generated(&format!("design/{name}-budgets.md"), &table, write)?;
    let series = models(p).map(|m| &m.review);
    let data = json!({"dataset":name, "models":MODELS, "series":series});
    generated(
        &format!("design/{name}-review.json"),
        &format!("{data}\n"),
        write,
    )?;
    scaled_panel(
        "Recall (%)",
        "Seed 42 · share of rows reviewed at left",
        true,
        2,
        &groups,
        100.,
    )
}

/// A fixed score cutoff can be applied to each arriving row. In contrast to
/// a top-k list it cannot promise a fixed workload, even on a new equal-size split.
fn transfer(name: &str, p: &Predictions, write: bool) -> Result<()> {
    let mut table = String::from(
        "| Model | Cutoff ≈ | Val. places | Val. hits ↑ | Test places | Test share | Test hits ↑ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let y = [labels(name, "validation")?, labels(name, "test")?];
    for (model, label) in models(p).into_iter().zip(MODELS) {
        let mut scores: Vec<_> = rows(model, "validation").iter().map(|r| r[2]).collect();
        let k = scores.len() / 10;
        let cutoff = *scores
            .select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a))
            .1;
        write!(table, "| {label} | {cutoff:.6} |")?;
        for ((split, _), labels) in SPLITS.into_iter().zip(&y) {
            let (mut places, mut found) = (0, 0);
            for (r, &y) in rows(model, split).iter().zip(labels) {
                if r[2] >= cutoff {
                    places += 1;
                    found += y as usize;
                }
            }
            if split == "validation" {
                ensure!(places >= k);
                write!(table, " {places} | {found} |")?;
            } else {
                writeln!(
                    table,
                    " {places} | {:.2}% | {found} |",
                    100. * places as f64 / labels.len() as f64
                )?;
            }
        }
    }
    generated(&format!("design/{name}-cutoff.md"), &table, write)
}

// Use the exact f32 training range. Membership in these groups is independent
// of the label, and the two partitions overlap with each other.
fn spam(p: &Predictions, write: bool) -> Result<String> {
    let messages = |split: &str| -> Result<_> {
        let mut reader = csv::Reader::from_path(format!("examples/spam/{split}.csv"))?;
        let header = reader.headers()?.clone();
        let mut features = vec![];
        for row in reader.records() {
            let row = row?;
            let mut x = [0_f32; 57];
            for (v, field) in x.iter_mut().zip(&row) {
                *v = field.parse()?;
            }
            features.push(x);
        }
        Ok((header, features))
    };
    let (header, train) = messages("train")?;
    let mut bounds = [(f32::INFINITY, f32::NEG_INFINITY); 57];
    for row in train {
        for ((lo, hi), x) in bounds.iter_mut().zip(row) {
            *lo = lo.min(x);
            *hi = hi.max(x);
        }
    }
    let cues = grid::CUES
        .iter()
        .map(|word| {
            let column = format!("word_freq_{word}");
            header
                .iter()
                .position(|h| h == column)
                .context("missing word")
        })
        .collect::<Result<Vec<_>>>()?;
    let mut table = String::from(
        "| Split | Messages | Rows | Spam | Misses + false alarms | Seed 42 loss ↓ | XGBoost loss ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut groups = vec![];
    for (split, title) in SPLITS {
        let (h, input) = messages(split)?;
        let labels = labels("spam", split)?;
        ensure!(h == header && input.len() == labels.len());
        let net = rows(&p.networks[0], split);
        let tree = rows(&p.trees, split);
        let mut slices = [(0_usize, 0_usize, 0_usize, 0_usize, 0., 0.); 4];
        for (i, x) in input.iter().enumerate() {
            let y = labels[i] as usize;
            let cue = cues.iter().any(|&j| x[j] > 0.);
            let outside = x.iter().zip(&bounds).any(|(x, (lo, hi))| x < lo || x > hi);
            for j in [usize::from(cue), 2 + usize::from(outside)] {
                let (n, pos, miss, alarm, a, b) = &mut slices[j];
                *n += 1;
                *pos += y;
                *miss += usize::from(y == 1 && net[i][0] == 0.);
                *alarm += usize::from(y == 0 && net[i][0] == 1.);
                *a -= net[i][1 + y].ln();
                *b -= tree[i][1 + y].ln();
            }
        }
        let mut bars = vec![];
        for ((n, pos, miss, alarm, a, b), label) in slices
            .into_iter()
            .zip(["No cue", "With cue", "In range", "Outside"])
        {
            ensure!(n > 0);
            let (a, b) = (a / n as f64, b / n as f64);
            writeln!(
                table,
                "| {title} | {label} | {n} | {pos} | {miss} + {alarm} | {a:.5} | {b:.5} |"
            )?;
            bars.push((label, a));
        }
        groups.push(Group { title, bars });
    }
    generated("design/spam-slices.md", &table, write)?;
    panel(
        "Log loss",
        "Seed 42 · two ways to group the same mail",
        false,
        4,
        &groups,
    )
}

fn bank(p: &Predictions, write: bool) -> Result<String> {
    #[derive(serde::Deserialize)]
    struct Contact {
        subscribed: usize,
        previous: usize,
        pdays_known: usize,
    }
    let mut table = String::from(
        "| Period | Earlier campaign | Days known | Observed | Seed 42 | Seed 7 | Seed 123 | XGBoost |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut groups = Vec::new();
    let mut timeline = vec![];
    for (split, title) in SPLITS {
        let calls = csv::Reader::from_path(format!("examples/bank/{split}.csv"))?
            .deserialize()
            .collect::<csv::Result<Vec<Contact>>>()?;
        let n = calls.len();
        ensure!(n == 8238);
        let mut partitions = vec![];
        let mut bars = vec![];
        for parts in 1..=4 {
            let mut blocks = vec![];
            for i in 0..parts {
                let (start, end) = (n * i / parts, n * (i + 1) / parts);
                let slice = &calls[start..end];
                let history = slice.iter().filter(|c| c.previous > 0).count();
                let days: usize = slice.iter().map(|c| c.pdays_known).sum();
                let observed: usize = slice.iter().map(|c| c.subscribed).sum();
                let expected =
                    models(p).map(|m| rows(m, split)[start..end].iter().map(|r| r[2]).sum::<f64>());
                blocks.push(
                    json!({"first":start+1,"last":end,"history":history,"days":days,
                    "observed":observed,"expected":expected}),
                );
                if parts == 3 {
                    write!(
                        table,
                        "| {title} {} | {history} | {days} | {observed} |",
                        i + 1
                    )?;
                    for count in expected {
                        write!(table, " {count:.1} |")?;
                    }
                    writeln!(table)?;
                    let rate = 100. * (observed as f64 - expected[0]).abs() / slice.len() as f64;
                    bars.push((["First", "Middle", "Last"][i], rate));
                }
            }
            partitions.push(blocks);
        }
        timeline.push(partitions);
        groups.push(Group { title, bars });
    }
    let data = json!({"models":MODELS,"timeline":timeline});
    generated("design/bank-timeline.json", &format!("{data}\n"), write)?;
    generated("design/bank-periods.md", &table, write)?;
    labeled_panel(
        "Rate gap (pt)",
        "Seed 42 · absolute gap in each third",
        "↓ Lower is better",
        2,
        &groups,
        0.,
    )
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let grid = verify(dir, grid::GRID, |_| Ok(()))?;
    let (paired, records) = signals::load(dir, REVIEW)?;
    let mut figures = vec![];
    for (i, p) in records.iter().enumerate() {
        let data = &paired["datasets"][i];
        let name = data["dataset"].as_str().context("missing dataset")?;
        selection(name, &grid, data, write)?;
        figures.extend(signals::paired(data, write)?);
        transfer(name, p, write)?;
        let recall = budgets(name, p, write)?;
        if name == "spam" {
            figures.push(("spam-recall", recall));
            figures.push(("spam-slices", spam(p, write)?));
        } else {
            figures.push(("bank-recall", recall));
            figures.push(("bank-periods", bank(p, write)?));
        }
    }
    Ok(figures)
}
