//! The viewer uses only the lesson's validation export. The comparison
//! figures use all three seeds and the fixed splits from the separate study.
use super::{Group, generated, panel};
use crate::compare::neighbor_votes::{self, METHODS, Outcome};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

fn digits(dir: &Path, write: bool) -> Result<()> {
    let records = neighbor_votes::lesson(dir)?;
    let digits = |split| -> Result<Vec<Vec<u8>>> {
        csv::Reader::from_path(format!("examples/digits/{split}.csv"))?
            .records()
            .map(|row| {
                let row = row?;
                ensure!(row.len() == 65);
                row.iter().map(|v| Ok(v.parse()?)).collect()
            })
            .collect()
    };
    let train = digits("train")?;
    let validation = digits("validation")?;
    let mut examples = vec![];
    // All five changes at 50% weight. Start with a fix and a lost answer.
    for (row, before, after) in [
        (205, 8, 1),
        (337, 2, 1),
        (34, 2, 6),
        (357, 8, 9),
        (418, 3, 9),
    ] {
        let example = &records[row - 1];
        let p = &example.0;
        let digit = &validation[row - 1];
        let mut mixed = [0.; 10];
        let neighbors = example.1.map(|(id, cosine)| {
            let other = &train[id];
            mixed[other[64] as usize] += 1.;
            json!({"row":id+1, "pixels":&other[..64], "label":other[64], "cosine":cosine})
        });
        for (x, probability) in mixed.iter_mut().zip(p) {
            *x = (*x / 3. + probability) / 2.;
        }
        let first =
            |values: &[f64]| (1..10).fold(0, |a, b| if values[b] > values[a] { b } else { a });
        ensure!(first(p) == before && first(&mixed) == after && p[before] < 0.95);
        examples.push(json!({"row":row, "truth":digit[64], "pixels":&digit[..64],
            "probabilities":p, "neighbors":neighbors}));
    }
    generated(
        "design/digit-votes.json",
        &(json!(examples).to_string() + "\n"),
        write,
    )
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let cases = neighbor_votes::verify(data, true)?;
    digits(data, write)?;
    let mut scores = String::from(
        "| Split | Method | Accuracy ↑ | Errors ↓ | Brier ↓ | Log loss ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut times = String::from(
        "| Split | Method | Load ms ↓ | Index ms ↓ | Predict ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut fits = String::from(
        "| Data | Seed | Epoch | Neural s ↓ | Peak MiB ↓ | Rounds | Tree s ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut errors = vec![];
    let mut losses = vec![];
    let mut time = vec![];
    let mut ram = vec![];
    for (case, title) in cases
        .iter()
        .rev()
        .zip(["Digits · test", "Letters · validation"])
    {
        let mut rows = String::from(
            "| Seed | Method | Correct ↑ | Brier ↓ | Log loss ↓ | Searched | Fixed ↑ | Lost ↓ | Both wrong¹ |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        );
        for fit in &case.fits {
            let net = &fit.network;
            let tree = fit.tree.as_ref().context("missing tree reference")?;
            writeln!(
                fits,
                "| {} | {} | {} | {:.3} | {:.2} | {} | {:.3} | {:.2} |",
                case.dataset,
                fit.seed,
                net.epoch,
                net.wall_seconds,
                net.peak_bytes.context("missing fit RAM")? as f64 / 1_048_576.,
                tree.epoch,
                tree.wall_seconds,
                tree.peak_bytes.context("missing tree RAM")? as f64 / 1_048_576.
            )?;
            for (method, r) in METHODS.iter().zip(&fit.results) {
                writeln!(
                    rows,
                    "| {} | {method} | {} | {:.5} | {:.5} | {} | {} | {} | {} |",
                    fit.seed,
                    r.correct,
                    r.brier,
                    r.log_loss,
                    r.searched,
                    r.helped,
                    r.hurt,
                    r.changed - r.helped - r.hurt
                )?;
            }
        }
        generated(&format!("design/votes-{}.md", case.dataset), &rows, write)?;
        let group = || Group {
            title,
            bars: vec![],
        };
        let (mut e, mut l, mut t, mut peak) = (group(), group(), group(), group());
        for (i, method) in METHODS.into_iter().enumerate() {
            let mean = |field: fn(&Outcome) -> f64| {
                case.fits.iter().map(|f| field(&f.results[i])).sum::<f64>() / case.fits.len() as f64
            };
            let correct = mean(|r| r.correct as f64);
            let count = case.queries as f64 - correct;
            let accuracy = 100. * correct / case.queries as f64;
            let loss = mean(|r| r.log_loss);
            let brier = mean(|r| r.brier);
            writeln!(
                scores,
                "| {title} | {method} | {accuracy:.2}% | {count:.2} | {brier:.5} | {loss:.5} |"
            )?;
            e.bars.push((method, count));
            l.bars.push((method, loss));
        }
        for s in case.summary()? {
            let mib = s.peak_mib.context("missing prediction RAM")?;
            writeln!(
                times,
                "| {title} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {mib:.2} |",
                s.method, s.load_ms, s.index_ms, s.predict_ms, s.wall_ms
            )?;
            t.bars.push((s.method, s.predict_ms));
            peak.bars.push((s.method, mib));
        }
        errors.push(e);
        losses.push(l);
        time.push(t);
        ram.push(peak);
    }
    generated("design/votes-scores.md", &scores, write)?;
    generated("design/votes-times.md", &times, write)?;
    generated("design/votes-fits.md", &fits, write)?;
    let quality = "Mean over three seeds · same rows per task";
    let speed = "Seed 42 · four threads · six-run median";
    Ok(vec![
        ("votes-loss", panel("Log loss", quality, false, 5, &losses)?),
        (
            "votes-errors",
            panel("Wrong answers", quality, false, 2, &errors)?,
        ),
        (
            "votes-predict",
            panel("CSV prediction (ms)", speed, false, 2, &time)?,
        ),
        ("votes-ram", panel("Peak RAM (MiB)", speed, false, 2, &ram)?),
    ])
}
