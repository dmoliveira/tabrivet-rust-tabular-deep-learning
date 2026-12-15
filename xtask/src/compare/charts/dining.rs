//! All unlike-grade pairs that looked identical to the original network.
use super::{Group, generated, grouped, panel};
use crate::compare::dining::{DESIGNS, SEEDS, Study, archived};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

const NAMES: [&str; 4] = ["Original", "Distance", "Cuisine", "Both"];

fn viewer(s: &Study, write: bool) -> Result<()> {
    let rows = csv::Reader::from_path("examples/restaurants/validation.csv")?
        .into_records()
        .collect::<csv::Result<Vec<_>>>()?;
    // Keep the real CSV row IDs but only send scores for venues in the viewer.
    let mut visits = std::collections::BTreeMap::new();
    for &i in s.pairs.iter().flatten() {
        if visits.contains_key(&i) {
            continue;
        }
        let v = &s.validation[i];
        let scores: Vec<_> = s.fits.iter().map(|f| f.validation_scores[i]).collect();
        visits.insert(
            i,
            json!({
                "diner": &rows[i][0], "id": &rows[i][1], "grade": rows[i][2].parse::<u8>()?,
                "km": v.km, "match": v.overlap, "scores": scores,
            }),
        );
    }
    let data = json!({
        "pairs": s.pairs, "visits": visits, "designs": NAMES, "seeds": SEEDS,
    })
    .to_string();
    ensure!(!data.contains("--") && !data.contains(['<', '>']));
    generated("design/dining.json", &(data + "\n"), write)
}

fn tables(s: &Study, write: bool) -> Result<()> {
    let mut data = String::from(
        "| Split | Rows | Diners | Venues | Missing tags | Match | Median km | >100 km |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (split, title) in [("train", "Training"), ("validation", "Validation")] {
        let d = &s.splits[split];
        writeln!(
            data,
            "| {title} | {} | {} | {} | {} | {} | {:.2} | {} |",
            d.rows, d.diners, d.venues, d.unknown_rows, d.matches, d.median_km, d.over_100_km
        )?;
    }
    generated("design/dining-splits.md", &data, write)?;
    let mut table = String::from(
        "| Inputs | Train ties | Valid. ties | NDCG@10 ↑ | MRR@10 ↑ | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut seeds = String::from(
        "| Inputs | Seed | Right / tied / wrong | NDCG@10 ↑ | MRR@10 ↑ | Best / ran | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (i, name) in NAMES.iter().enumerate() {
        let design = DESIGNS[i].0;
        let m = s.summary(i);
        writeln!(
            table,
            "| {name} | {} | {} | {:.6} | {:.6} | {:.2} | {:.2} |",
            s.splits["train"].collisions[design],
            s.splits["validation"].collisions[design],
            m.ndcg,
            m.mrr,
            m.ms,
            m.mib.context("missing fit peak")?
        )?;
        for f in s.fits.iter().skip(i).step_by(NAMES.len()) {
            let scores = &f.validation_scores;
            let [mut right, mut tied, mut wrong] = [0; 3];
            for &[a, b] in &s.pairs {
                if scores[a] > scores[b] {
                    right += 1;
                } else if scores[a] == scores[b] {
                    tied += 1;
                } else {
                    wrong += 1;
                }
            }
            writeln!(
                seeds,
                "| {name} | {} | {right} / {tied} / {wrong} | {:.6} | {:.6} | {} / {} | {:.2} | {:.2} |",
                f.seed,
                f.ndcg_at_10,
                f.mrr_at_10,
                f.best_epoch,
                f.completed_epochs,
                1000. * f.process.wall_seconds,
                f.process.peak_rss_bytes.context("missing fit peak")? as f64 / 1_048_576.
            )?;
        }
    }
    generated("design/dining-scores.md", &table, write)?;
    generated("design/dining-seeds.md", &seeds, write)
}

// Signed changes share a symmetric axis across all nine comparisons.
fn changes(s: &Study) -> Result<String> {
    let mut desc = String::from(
        "Validation NDCG@10 change from the same seed without added inputs. Higher is better.",
    );
    let mut marks = String::new();
    for (i, name) in NAMES.iter().enumerate().skip(1) {
        let y = 88 + 104 * (i - 1);
        write!(desc, " {name}:")?;
        writeln!(
            marks,
            r#"<text x="20" y="{y}" font-weight="650">{name}</text>"#
        )?;
        for (j, delta) in s.summary(i).changes.into_iter().enumerate() {
            ensure!(delta.abs() <= 0.04);
            let offset = 104. * delta / 0.04;
            let x = 190. + offset.min(0.);
            let y = y + 23 * (j + 1);
            let seed = SEEDS[j];
            let fill = if delta < 0. { "loss" } else { "gain" };
            write!(desc, " seed {seed}: {delta:+.6}.")?;
            writeln!(
                marks,
                r#"<g transform="translate(0 {y})">
<text x="20" font-size="14">Seed {seed}</text>
<rect x="86" y="-11" width="208" height="11" rx="3" fill="var(--rail)"/>
<rect x="{x:.2}" y="-11" width="{:.2}" height="11" rx="2" fill="var(--{fill})"/>
<path d="M190 -14v17" stroke="var(--ink)"/>
<text x="400" text-anchor="end" font-family="ui-monospace,monospace">{delta:+.6}</text>
</g>"#,
                offset.abs()
            )?;
        }
    }
    Ok(format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="420" height="373" viewBox="0 0 420 373" role="img">
<title>NDCG@10 change by seed</title><desc>{desc}</desc>
<style>
svg {{ --paper:#f2f8f5; --ink:#163b3a; --gain:#087263; --loss:#b74919; --rail:#d9e9e4 }}
@media (prefers-color-scheme:dark) {{ svg {{ --paper:#122d2f; --ink:#edf7f2; --gain:#80e0bd; --loss:#ffac78; --rail:#2c5050 }} }}
</style>
<rect width="420" height="373" rx="15" fill="var(--paper)"/>
<g fill="var(--ink)" font-family="system-ui,sans-serif" font-size="16">
<text x="20" y="32" font-size="20" font-weight="700">NDCG@10 change</text>
<text x="400" y="31" text-anchor="end" font-size="14">↑ Higher is better</text>
<g text-anchor="middle" font-size="14"><text x="86" y="59">−0.04</text><text x="190" y="59">0</text><text x="294" y="59">+0.04</text></g>
{marks}</g></svg>
"#
    ))
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let s = archived(data)?;
    viewer(&s, write)?;
    tables(&s, write)?;
    let groups = [("train", "Training"), ("validation", "Validation")].map(|(key, title)| {
        let split = &s.splits[key];
        Group {
            title,
            bars: DESIGNS
                .iter()
                .zip(NAMES)
                .map(|(&(id, _), label)| (label, split.collisions[id] as f64))
                .collect(),
        }
    });
    let scope = format!(
        "{} training · {} validation preferences",
        grouped(s.splits["train"].unequal_pairs as u64),
        s.splits["validation"].unequal_pairs
    );
    Ok(vec![
        (
            "dining-ties",
            panel("Input ties", &scope, false, 0, &groups)?,
        ),
        ("dining-changes", changes(&s)?),
    ])
}
