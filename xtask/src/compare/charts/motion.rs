//! Account for both the first guess and the probability of the correct activity.
use super::{Group, generated, number, scaled_panel, signals::Predictions};
use crate::compare::digest;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt::Write, fs, path::Path};

const NAMES: [&str; 6] = [
    "Walking",
    "Upstairs",
    "Downstairs",
    "Sitting",
    "Standing",
    "Lying",
];

#[derive(Deserialize)]
struct Window {
    subject: usize,
    activity: usize,
}

#[derive(Default)]
struct Outcome {
    rows: usize,
    loss: [f64; 2],
    correct: [usize; 2],
    confidence: f64,
    below_one_percent: [usize; 2],
}

impl Outcome {
    fn add(&mut self, hit: [bool; 2], truth: [f64; 2], confidence: f64) {
        self.rows += 1;
        self.confidence += confidence;
        for i in 0..2 {
            self.loss[i] -= truth[i].max(f64::EPSILON).ln();
            self.correct[i] += usize::from(hit[i]);
            self.below_one_percent[i] += usize::from(truth[i] < 0.01);
        }
    }

    fn accuracy(&self, i: usize) -> f64 {
        100. * self.correct[i] as f64 / self.rows as f64
    }
}

fn epochs(dir: &Path, data: &Value, write: bool) -> Result<()> {
    let path = dir.join("motion-epochs.jsonl");
    ensure!(digest(&path)? == "94cff36433d62c1889b2cb41eeb890e98c309b38a08ddcf7f97fa5ab35be65ea");
    let rows = fs::read_to_string(path)?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<Value>>>()?;
    let fit = &data["fits"][0]["TabRivet"];
    ensure!(
        rows.len() == 13
            && rows[0]["seed"] == 42
            && rows[0]["inputs"]["train"] == data["inputs"]["train"]
            && rows[0]["inputs"]["validation"] == data["inputs"]["validation"]
            && rows[12]["status"] == "early_stopped"
            && fit["completed_epochs"] == 11
    );
    let mut table = String::from(
        "| Epoch | Updates | Log loss ↓ | Accuracy ↑ | Macro F1 ↑ |\n| ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut best = f64::INFINITY;
    for (i, row) in rows[1..12].iter().enumerate() {
        let v = &row["validation"];
        let loss = number(&v["log_loss"])?;
        ensure!(
            row["event"] == "epoch"
                && row["epoch"] == i + 1
                && row["updates"] == 47 * (i + 1)
                && v["rows"] == 1390
                && row["improved"] == (loss < best)
        );
        if loss < best {
            best = loss;
            ensure!(
                fit["epoch"] == i + 1
                    && (number(&fit["scores"]["validation"]["log_loss"])? - loss).abs() < 1e-12
            );
        }
        writeln!(
            table,
            "| {} | {} | {loss:.5} | {:.2}% | {:.4} |",
            i + 1,
            row["updates"],
            100. * number(&v["accuracy"])?,
            number(&v["macro_f1"])?
        )?;
    }
    generated("design/motion-epochs.md", &table, write)
}

fn confusion(counts: &[[usize; 6]; 6], write: bool) -> Result<String> {
    let short = ["Walk", "Up", "Down", "Sit", "Stand", "Lie"];
    let mut html = String::from(
        "<table class=\"tr-motion-grid\">\n<caption>Actual activity down the side · Guess across the top. Up and Down mean stairs.</caption>\n<thead><tr><th scope=\"col\">Actual</th>",
    );
    for name in short {
        write!(html, "<th scope=\"col\">{name}</th>")?;
    }
    html.push_str("</tr></thead>\n<tbody>\n");
    let mut recall = Group {
        title: "Correct within each true activity",
        bars: vec![],
    };
    for (i, row) in counts.iter().enumerate() {
        write!(html, "<tr><th scope=\"row\">{}</th>", short[i])?;
        for count in row {
            write!(html, "<td>{count}</td>")?;
        }
        html.push_str("</tr>\n");
        recall.bars.push((
            NAMES[i],
            100. * row[i] as f64 / row.iter().sum::<usize>() as f64,
        ));
    }
    html.push_str("</tbody>\n</table>\n");
    generated("design/motion-confusion.html", &html, write)?;
    scaled_panel(
        "Recall (%)",
        "Validation · 1,390 windows · seed 42",
        true,
        2,
        &[recall],
        100.,
    )
}

pub(super) fn figures(
    dir: &Path,
    data: &Value,
    p: &Predictions,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    epochs(dir, data, write)?;
    let mut viewer = vec![];
    let mut counts = [[0; 6]; 6];
    let mut subjects = Group {
        title: "Correct within each person",
        bars: vec![],
    };
    let mut people = String::from(
        "| Split · person | Windows | Network correct ↑ | Trees correct ↑ | Net loss ↓ | Tree loss ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut paired = String::from(
        "| Correct guess | Val. rows | Δ loss sum | Test rows | Δ loss sum |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut confidence = String::from(
        "| Test · person | Windows | Mean confidence | Accuracy ↑ | True class below 1% |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut example = String::from(
        "| Row 520 · standing | Guess | Probability of standing | Log loss ↓ |\n| --- | --- | ---: | ---: |\n",
    );
    let mut outcomes: [[Outcome; 4]; 2] = Default::default();
    for (s, (split, label)) in [("validation", "Val."), ("test", "Test")]
        .into_iter()
        .enumerate()
    {
        let mut by_id = BTreeMap::<usize, Outcome>::new();
        let mut all = Outcome::default();
        let mut reader = csv::Reader::from_path(format!("examples/motion/{split}.csv"))?;
        let net = &p.networks[0].predictions[split];
        let trees = &p.trees.predictions[split];
        for (i, record) in reader.deserialize::<Window>().enumerate() {
            let Window { subject, activity } = record?;
            let start = i * 7;
            let a = &net[start..start + 7];
            let b = &trees[start..start + 7];
            let hit = [a, b].map(|row| row[0] == activity as f64);
            let truth = [a, b].map(|row| row[activity + 1] / row[1..].iter().sum::<f64>());
            let top = a[a[0] as usize + 1] / a[1..].iter().sum::<f64>();
            by_id.entry(subject).or_default().add(hit, truth, top);
            all.add(hit, truth, top);
            outcomes[s][2 * usize::from(!hit[0]) + usize::from(!hit[1])].add(hit, truth, top);
            if s == 0 {
                if i == 520 {
                    ensure!(subject == 16 && activity == 4 && a[0] == 3. && b[0] == 3.);
                    for (model, value) in ["TabRivet", "XGBoost"].into_iter().zip(truth) {
                        writeln!(
                            example,
                            "| {model} | Sitting | {:.3}% | {:.2} |",
                            100. * value,
                            -value.ln()
                        )?;
                    }
                }
                let guess = a[0] as usize;
                counts[activity][guess] += 1;
                viewer.push(json!([
                    subject, activity, guess, a[1], a[2], a[3], a[4], a[5], a[6]
                ]));
            }
        }
        ensure!(all.rows * 7 == net.len() && by_id.len() == [4, 9][s]);
        ensure!(all.below_one_percent == [[0, 52], [9, 45]][s]);
        if s == 0 {
            ensure!(by_id[&16].below_one_percent[1] == all.below_one_percent[1]);
        } else {
            for (name, v) in by_id
                .iter()
                .map(|(k, v)| (k.to_string(), v))
                .chain([("All".into(), &all)])
            {
                writeln!(
                    confidence,
                    "| {name} | {} | {:.2}% | {:.2}% | {} |",
                    v.rows,
                    100. * v.confidence / v.rows as f64,
                    v.accuracy(0),
                    v.below_one_percent[0]
                )?;
            }
        }
        for (id, v) in by_id {
            if s == 0 {
                let name = match id {
                    7 => "Person 7",
                    16 => "Person 16",
                    23 => "Person 23",
                    29 => "Person 29",
                    _ => anyhow::bail!("unexpected validation subject"),
                };
                subjects.bars.push((name, v.accuracy(0)));
            }
            writeln!(
                people,
                "| {label} · {id} | {} | {} ({:.2}%) | {} ({:.2}%) | {:.4} | {:.4} |",
                v.rows,
                v.correct[0],
                v.accuracy(0),
                v.correct[1],
                v.accuracy(1),
                v.loss[0] / v.rows as f64,
                v.loss[1] / v.rows as f64
            )?;
        }
    }
    for (i, label) in ["Both", "Network only", "Trees only", "Neither"]
        .into_iter()
        .enumerate()
    {
        write!(paired, "| {label} |")?;
        for group in &outcomes {
            let o = &group[i];
            write!(paired, " {} | {:+.2} |", o.rows, o.loss[1] - o.loss[0])?;
        }
        writeln!(paired)?;
    }
    ensure!(
        viewer.get(173).context("missing standing example")?[2] == 3
            && counts[4][3] == 96
            && counts[3][4] == 32
    );
    generated(
        "design/motion-view.json",
        &format!("{}\n", serde_json::to_string(&viewer)?),
        write,
    )?;
    generated("design/motion-people.md", &people, write)?;
    generated("design/motion-misses.md", &paired, write)?;
    generated("design/motion-example.md", &example, write)?;
    generated("design/motion-confidence.md", &confidence, write)?;
    Ok(vec![
        (
            "motion-people",
            scaled_panel(
                "Accuracy (%)",
                "Validation · four people · seed 42",
                true,
                2,
                &[subjects],
                100.,
            )?,
        ),
        ("motion-recall", confusion(&counts, write)?),
    ])
}
