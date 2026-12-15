//! Keep the validation choice, later purchases and serving costs separate.
use super::{Group, generated, grouped, number, panel};
use crate::compare::shoppers::{Study, archived, speed};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn viewer(data: &Value, write: bool) -> Result<()> {
    let mut names = vec![];
    for row in csv::Reader::from_path("examples/retail/catalog.csv")?.deserialize() {
        let (id, name): (usize, String) = row?;
        ensure!(id == names.len() && !name.is_empty());
        names.push(name);
    }
    ensure!(names.len() == 128);
    let examples = &data["walkthroughs"];
    for key in ["gain", "loss"] {
        let items = examples[key]["items"]
            .as_array()
            .context("missing walkthrough")?;
        ensure!(items.iter().filter(|i| i["bought"] == true).count() == 1);
        // The example subset was selected on seed 42. Make sure it also
        // includes both complete top tens for every other selectable seed.
        for seed in 0..3 {
            for model in 0..2 {
                let mut ranks = vec![];
                for row in items {
                    let r = row["ranks"][seed][model].as_u64().context("missing rank")?;
                    if r <= 10 {
                        ranks.push(r);
                    }
                }
                ranks.sort_unstable();
                ensure!(ranks.into_iter().eq(1..=10), "incomplete example ranking");
            }
        }
    }
    let text = json!({"walkthroughs":examples,"names":names}).to_string();
    ensure!(
        !text.contains("--") && !text.contains(['<', '>']),
        "unsafe HTML comment"
    );
    generated("design/shoppers.json", &(text + "\n"), write)
}

fn scores(s: &Study, write: bool) -> Result<()> {
    let mut grid = String::from(
        "| Added vote | 42 | 7 | 123 | Mean NDCG@10 ↑ | Mean MRR@10 ↑ | Wall s ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (j, label) in ["None", "10", "50", "200"].iter().enumerate() {
        let (mut ndcg, mut mrr, mut wall, mut bytes) = (0., 0., 0., 0.);
        write!(grid, "| {label} |")?;
        for f in s.fits.iter().skip(j).step_by(4) {
            let n = number(&f.validation["ndcg_at_10"])?;
            write!(grid, " {n:.6} |")?;
            ndcg += n;
            mrr += number(&f.validation["mrr_at_10"])?;
            wall += f.process.wall_seconds;
            bytes += f.process.peak_rss_bytes.context("missing fit RAM")? as f64;
        }
        writeln!(
            grid,
            " {:.6} | {:.6} | {:.2} | {:.2} |",
            ndcg / 3.,
            mrr / 3.,
            wall / 3.,
            bytes / (3. * 1_048_576.)
        )?;
    }
    generated("design/shoppers-selection.md", &grid, write)?;
    let mut test = String::from(
        "| Seed | Model | Epoch | NDCG@10 ↑ | MRR@10 ↑ | Items hit ↑ | Lists hit ↑ | Wall ms ↓ | Peak MiB ↓ |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for f in &s.fits {
        let Some(t) = &f.test else { continue };
        let k = &t.metrics["at_k"][3];
        ensure!(k["k"] == 10);
        writeln!(
            test,
            "| {} | {} | {} | {:.6} | {:.6} | {} | {} | {:.1} | {:.2} |",
            f.seed,
            if f.design == "base" {
                "Base"
            } else {
                "Vote 200"
            },
            f.best_epoch,
            number(&k["ndcg"])?,
            number(&k["mrr"])?,
            grouped(k["hits"].as_u64().context("hits")?),
            grouped(k["groups_with_hit"].as_u64().context("lists hit")?),
            1000. * t.process.wall_seconds,
            t.process.peak_rss_bytes.context("missing evaluation RAM")? as f64 / 1_048_576.
        )?;
    }
    generated("design/shoppers-test.md", &test, write)
}

// Counts across lists repeat each shopper once per seed. The paired analysis
// instead averages the three runs before comparing each shopper.
fn movements(s: &Study, write: bool) -> Result<()> {
    let mut lists = String::from(
        "| Split | Lists | Purchased items in ten ↑ | Lists with a hit ↑ | First-time hits Δ | Repeat hits Δ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut groups = String::from(
        "| Split | Training list? | Earlier products | Shoppers | NDCG@10 change ↑ | Better / tied / worse |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let test = s.test.as_ref().context("missing held-out shoppers")?;
    for (label, split) in [("Validation", &s.validation), ("Test", test)] {
        let count = |v: &Value| v.as_u64().context("missing shopper count");
        let pooled = &split["pooled"];
        let counts = |key: &str| -> Result<[u64; 2]> {
            let v = &pooled[key]["counts"];
            Ok([count(&v[0])?, count(&v[1])?])
        };
        let change = |key: &str| -> Result<i64> {
            let m = &pooled["purchases"][key];
            Ok(count(&m["entered"])? as i64 - count(&m["exited"])? as i64)
        };
        let [a, b] = counts("items")?;
        let [x, y] = counts("any")?.map(grouped);
        let (new, repeat) = (change("new")?, change("repeat")?);
        let n = count(&pooled["n"])?;
        ensure!(new + repeat == b as i64 - a as i64 && n == 3 * count(&split["eligible"])?);
        writeln!(
            lists,
            "| {label} | {} | {} → {} | {x} → {y} | {new:+} | {repeat:+} |",
            grouped(n),
            grouped(a),
            grouped(b)
        )?;
        let mut total = 0;
        for (listed, training) in [("unlisted", "No"), ("listed", "Yes")] {
            for bucket in ["1-5", "6-15", "16+"] {
                let group = &split["subgroups"][format!("{listed}_history{bucket}")];
                let n = count(&group["n"])?;
                let ndcg = &group["ndcg"];
                let [a, b, c] = serde_json::from_value::<[u64; 3]>(ndcg["bew"].clone())?;
                ensure!(a + b + c == n);
                total += n;
                writeln!(
                    groups,
                    "| {label} | {training} | {} | {n} | {:+.6} | {a} / {b} / {c} |",
                    bucket.replace('-', "–"),
                    number(&ndcg["delta"])?
                )?;
            }
        }
        ensure!(total == count(&split["eligible"])?);
    }
    generated("design/shoppers-lists.md", &lists, write)?;
    generated("design/shoppers-groups.md", &groups, write)
}

// Plot paired differences about zero. A positional mark shows the estimate,
// line ends show the two percentiles, and all three numbers are printed.
fn intervals(s: &Study) -> Result<String> {
    let mut desc = String::from(
        "Vote 200 minus base. Higher is better. 95% paired shopper bootstrap intervals.",
    );
    let mut marks = String::new();
    let mut y = 90;
    let test = s.test.as_ref().context("missing held-out shoppers")?;
    for (key, metric) in [("ndcg", "NDCG@10"), ("mrr", "MRR@10")] {
        writeln!(
            marks,
            r#"<text x="18" y="{y}" font-weight="700">{metric} ↑</text>"#
        )?;
        for (split, data, color) in [("Validation", &s.validation, "rust"), ("Test", test, "ink")] {
            let row = &data["shopper"][key];
            let (lo, delta, hi) = (
                number(&row["ci95"][0])?,
                number(&row["delta"])?,
                number(&row["ci95"][1])?,
            );
            ensure!(-0.012 <= lo && lo <= delta && delta <= hi && hi <= 0.012);
            let [a, x, b] = [lo, delta, hi].map(|d| 260. + 150. * d / 0.012);
            let label = format!("{delta:+.6}  [{lo:+.6}, {hi:+.6}]");
            write!(desc, " {metric} {split}: {label}.")?;
            y += 24;
            writeln!(
                marks,
                r#"<g transform="translate(0 {y})">
<text x="18" y="5">{split}</text>
<path stroke="var(--dim)" stroke-dasharray="3 3" d="M110 0H410"/>
<path stroke="var(--dim)" stroke-width="1.5" d="M260 -11V11"/>
<path stroke="var(--{color})" fill="none" stroke-width="3" d="M{a:.2} -6v12m0 -6H{b:.2}m0 -6v12"/>
<circle cx="{x:.2}" cy="0" r="6" fill="var(--{color})" stroke="var(--paper)"/>
<text x="260" y="23" text-anchor="middle" font-family="ui-monospace,monospace" font-size="14">{label}</text>
</g>"#
            )?;
            y += 28;
        }
        y += 27;
    }
    Ok(format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="430" height="352" viewBox="0 0 430 352" role="img">
<title>Change in ranking score with 200 neighbors</title>
<desc>{desc}</desc>
<style>
svg {{ --paper:#f2f8f5; --ink:#163b3a; --dim:#678781; --rust:#b74919; }}
@media (prefers-color-scheme:dark) {{ svg {{ --paper:#122d2f; --ink:#edf7f2; --dim:#74998c; --rust:#ffac78; }} }}
</style>
<rect width="430" height="352" rx="15" fill="var(--paper)"/>
<g fill="var(--ink)" font-family="system-ui,sans-serif" font-size="16">
<text x="18" y="30" font-size="19" font-weight="700">Vote 200 − base · 95% intervals</text>
<g text-anchor="middle" font-size="14"><text x="110" y="59">−0.012</text><text x="260" y="59">0</text><text x="404" y="59">+0.012</text></g>
{marks}</g>
</svg>
"##
    ))
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let s = archived(data)?;
    viewer(&s.validation, write)?;
    scores(&s, write)?;
    movements(&s, write)?;
    let mut table = String::from(
        "| Pool | Rows scored | NDCG@10 ↑ | Rank ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut times, mut peaks) = (vec![], vec![]);
    for case in &s.serving {
        let title = if case.pool.is_none() {
            "All 128 products"
        } else {
            "Up to 50 text matches"
        };
        let stats = case.check(&s.fits)?;
        let (a, b) = (stats.previous, stats.current);
        let left = a.peak_mib.context("missing base peak")?;
        let right = b.peak_mib.context("missing vote peak")?;
        let group = |x, y| Group {
            title,
            bars: vec![("Base", x), ("Vote 200", y)],
        };
        times.push(group(a.operation_ms, b.operation_ms));
        peaks.push(group(left, right));
        let [control, vote] = case
            .reports
            .each_ref()
            .map(|r| &r["validation"]["ndcg_at_10"]);
        writeln!(
            table,
            "| {title} | {} | {:.5} → {:.5} | {:.2} → {:.2} | {:.2} → {:.2} | {left:.2} → {right:.2} |",
            grouped(case.rows),
            number(control)?,
            number(vote)?,
            a.operation_ms,
            b.operation_ms,
            a.wall_ms,
            b.wall_ms
        )?;
    }
    generated("design/shoppers-serving.md", &table, write)?;
    let mut costs = String::from(
        "| Pool | Metric ↓ | Heap | Bounded buffer | Paired Δ | Lower in |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let (mut rank, mut peak) = (vec![], vec![]);
    let [saved, repeat] = speed::archived(data, &s)?;
    for (case, comparison) in s.serving.iter().zip(saved) {
        let (title, pool) = if case.pool.is_none() {
            ("All 128 products", "All")
        } else {
            ("Up to 50 text matches", "Text")
        };
        let (a, b) = (comparison.previous, comparison.current);
        let left = a.peak_mib.context("missing previous peak")?;
        let right = b.peak_mib.context("missing current peak")?;
        let delta = comparison.paired_peak_mib.context("missing paired peak")?;
        let group = |x, y| Group {
            title,
            bars: vec![("Before", x), ("After", y)],
        };
        rank.push(group(a.operation_ms, b.operation_ms));
        peak.push(group(left, right));
        for (name, old, new, diff, wins) in [
            (
                "Rank ms",
                a.operation_ms,
                b.operation_ms,
                comparison.paired_ms,
                comparison.faster,
            ),
            (
                "Wall ms",
                a.wall_ms,
                b.wall_ms,
                comparison.paired_wall_ms,
                comparison.wall_faster,
            ),
            (
                "Peak MiB",
                left,
                right,
                delta,
                comparison.lower_peak.context("missing paired RAM")?,
            ),
        ] {
            writeln!(
                costs,
                "| {pool} | {name} | {old:.2} | {new:.2} | {diff:+.2} | {wins}/6 |"
            )?;
        }
    }
    generated("design/shopper-speed.md", &costs, write)?;
    let mut check = String::from(
        "| Pool | Rank ms ↓ | Paired Δ ms | Faster in | Wall ms ↓ | Peak MiB ↓ | Paired Δ MiB |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (pool, c) in ["All", "Text"].into_iter().zip(repeat) {
        let (a, b) = (c.previous, c.current);
        writeln!(
            check,
            "| {pool} | {:.2} → {:.2} | {:+.2} | {}/6 | {:.2} → {:.2} | {:.2} → {:.2} | {:+.2} |",
            a.operation_ms,
            b.operation_ms,
            c.paired_ms,
            c.faster,
            a.wall_ms,
            b.wall_ms,
            a.peak_mib.context("missing refit peak")?,
            b.peak_mib.context("missing refit peak")?,
            c.paired_peak_mib.context("missing refit delta")?
        )?;
    }
    generated("design/shopper-refit.md", &check, write)?;
    let scope = "2,920 validation lists · six timed rounds";
    let same = "Same vote200 model · 2,920 validation lists";
    Ok(vec![
        ("shoppers-change", intervals(&s)?),
        (
            "shoppers-time",
            panel("Rerank (ms)", scope, false, 2, &times)?,
        ),
        (
            "shoppers-ram",
            panel("Peak RSS (MiB)", scope, false, 2, &peaks)?,
        ),
        (
            "shopper-speed",
            panel("Rerank (ms)", same, false, 2, &rank)?,
        ),
        (
            "shopper-peak",
            panel("Peak RSS (MiB)", same, false, 2, &peak)?,
        ),
    ])
}
