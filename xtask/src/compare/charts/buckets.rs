//! All values come from the verified archive. Model quality is a mean over
//! seeds. Request rates and percentiles are medians over seed-42 processes.
use super::{Group, generated, grouped, panel};
use crate::compare::{
    atlas::Timing,
    paired::buckets::{self, Engine, Fit, Study, serve},
    report::median,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const MIB: f64 = 1_048_576.;
const INPUTS: [(usize, &str); 3] = [(0, "Base"), (256, "Hash 256"), (1024, "Hash 1,024")];

fn mean(scores: [[f64; 4]; 3]) -> [f64; 4] {
    std::array::from_fn(|j| scores.iter().map(|r| r[j]).sum::<f64>() / 3.)
}

fn peaks(times: [&Timing; 3]) -> Result<[u64; 3]> {
    let [a, b, c] = times.map(|t| t.peak_rss_bytes.context("missing published peak"));
    Ok([a?, b?, c?])
}

fn middle(values: [u64; 3]) -> u64 {
    let mut v = values;
    v.sort_unstable();
    v[1]
}

fn ms(t: &Timing) -> f64 {
    1e3 * t.wall_seconds
}

fn quality(study: &Study, write: bool) -> Result<()> {
    let header = "| Learner | Inputs | Log loss ↓ | AP ↑ | ROC AUC ↑ | Brier ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n";
    let mut tables = [header.to_owned(), header.to_owned()];
    let mut pairs = String::from(
        "| Learner | Buckets | Seed | Step | Δ loss ↓ | Δ AP ↑ | Δ AUC ↑ | Δ Brier ↓ |\n| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    for engine in [Engine::TabRivet, Engine::XGBoost] {
        let base = study.paired(engine, 0, false)?;
        for (n, label) in INPUTS {
            let fits = study.paired(engine, n, false)?;
            let chosen = study.choices[&format!("{engine:?}")] == n;
            let style = if chosen { "**" } else { "" };
            for (table, split) in tables.iter_mut().zip(["validation", "test"]) {
                let [loss, ap, auc, bs] = mean(fits.map(|f| f.exports[split].score.values()));
                writeln!(
                    table,
                    "| {engine:?} | {style}{label}{style} | {loss:.6} | {ap:.6} | {auc:.6} | {bs:.6} |"
                )?;
            }
            if n == 0 {
                continue;
            }
            let mut deltas = [[0.; 4]; 3];
            for (i, (a, b)) in base.into_iter().zip(fits).enumerate() {
                let x = a.exports["test"].score.values();
                let y = b.exports["test"].score.values();
                deltas[i] = std::array::from_fn(|j| y[j] - x[j]);
                let [l, p, r, s] = deltas[i];
                writeln!(
                    pairs,
                    "| {engine:?} | {n} | {} | {} → {} | {l:+.6} | {p:+.6} | {r:+.6} | {s:+.6} |",
                    a.case.seed, a.selected, b.selected
                )?;
            }
            let [l, p, r, s] = mean(deltas);
            writeln!(
                pairs,
                "| {engine:?} | {n} | Mean | — | **{l:+.6}** | {p:+.6} | {r:+.6} | {s:+.6} |"
            )?;
        }
    }
    generated("design/buckets-validation.md", &tables[0], write)?;
    generated("design/buckets-test.md", &tables[1], write)?;
    generated("design/buckets-pairs.md", &pairs, write)
}

fn manual(study: &Study, write: bool) -> Result<()> {
    let mut table = String::from(
        "| Buckets | Prepare ms ↓ | Peak MiB ↓ | Prepare + fit ms ↓ | Extra ms ↓ | Prepare test ms ↓ | Peak MiB ↓ |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for n in [256, 1024] {
        let native = study.paired(Engine::TabRivet, n, false)?;
        let control = study.paired(Engine::TabRivet, n, true)?;
        let prep = control.map(|f| &study.preparation[&f.case.name()]);
        let mut total = [0, 1, 2].map(|i| ms(prep[i]) + ms(&control[i].process));
        let mut delta = [0, 1, 2].map(|i| total[i] - ms(&native[i].process));
        let test = &study.preparation[&format!("manual_{n}-test")];
        writeln!(
            table,
            "| {n} | {:.3} | {:.2} | {:.3} | {:+.3} | {:.3} | {:.2} |",
            median(&mut prep.map(ms)),
            middle(peaks(prep)?) as f64 / MIB,
            median(&mut total),
            median(&mut delta),
            ms(test),
            test.peak_rss_bytes.context("test RSS")? as f64 / MIB
        )?;
    }
    generated("design/buckets-prep.md", &table, write)
}

// Arrays stay in [42, 7, 123] order for fitted models, [1, 2, 3] for requests.
fn view(fits: [&Fit; 3], trials: &[&serve::Trial]) -> Result<Value> {
    ensure!(trials.len() == 3);
    let case = fits[0].case;
    Ok(json!({
        "engine":case.engine,"buckets":case.buckets,"manual":case.manual,
        "validation":fits.map(|f| f.exports["validation"].score),
        "test":fits.map(|f| f.exports["test"].score),
        "fit":fits.map(|f| ms(&f.process)),
        "fit_peak":peaks(fits.map(|f| &f.process))?,
        "export":fits.map(|f| ms(&f.exports["test"].process)),
        "export_peak":peaks(fits.map(|f| &f.exports["test"].process))?,
        "model":fits.map(|f| f.model_bytes),
        "requests":trials.iter().map(|t| json!({
            "p50":t.p50,"p95":t.p95,"p99":t.p99,"rate":t.rate,"peak":t.peak
        })).collect::<Vec<_>>(),
    }))
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let buckets::Replay {
        study,
        calls,
        example,
    } = buckets::verified(data)?;
    quality(&study, write)?;
    manual(&study, write)?;
    let mut costs = String::from(
        "| Learner | Input | Fit ms ↓ | Peak MiB ↓ | Test ms ↓ | Peak MiB ↓ | Model bytes ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut latency = String::from(
        "| Learner | Input | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Calls/s ↑ | Peak MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut rows = vec![];
    let mut examples = vec![];
    let mut products = String::from(
        "| Learner | Inputs | Harmonica · bought | Bunting · not bought |\n| --- | --- | ---: | ---: |\n",
    );
    let mut plots = std::array::from_fn::<_, 2, _>(|_| {
        INPUTS.map(|(_, title)| Group {
            title,
            bars: vec![],
        })
    });
    for (engine, name) in [(Engine::TabRivet, "TabRivet"), (Engine::XGBoost, "XGBoost")] {
        for external in [false, true] {
            for (i, (n, label)) in INPUTS.into_iter().enumerate() {
                if external && (engine == Engine::XGBoost || n == 0) {
                    continue;
                }
                let input = if external {
                    label.replace("Hash", "Manual")
                } else {
                    label.into()
                };
                let fits = study.paired(engine, n, external)?;
                let case = fits[0].case;
                let trials = calls.iter().filter(|t| t.case == case).collect::<Vec<_>>();
                rows.push(view(fits, &trials)?);
                let t = serve::summary(&calls, case);
                let peak = t.peak.context("missing published request peak")? as f64 / MIB;
                writeln!(
                    latency,
                    "| {name} | {input} | {:.3} | {:.3} | {:.3} | {} | {peak:.2} |",
                    t.p50,
                    t.p95,
                    t.p99,
                    grouped(t.rate.round() as u64)
                )?;
                let train = fits.map(|f| &f.process);
                let test = fits.map(|f| &f.exports["test"].process);
                writeln!(
                    costs,
                    "| {name} | {input} | {:.2} | {:.2} | {:.2} | {:.2} | {} |",
                    median(&mut train.map(ms)),
                    middle(peaks(train)?) as f64 / MIB,
                    median(&mut test.map(ms)),
                    middle(peaks(test)?) as f64 / MIB,
                    grouped(middle(fits.map(|f| f.model_bytes)))
                )?;
                if !external {
                    let pair = fits.map(|f| example[&f.exports["validation"].csv_sha256]);
                    ensure!(n == 1024 || pair.iter().all(|p| p[0] == p[1]));
                    examples.push(json!({"engine":name, "buckets":n, "p":pair}));
                    let [a, b] = pair[0].map(|p| p * 100.);
                    writeln!(products, "| {name} | {label} | {a:.4}% | {b:.4}% |")?;
                    plots[0][i].bars.push((name, t.p95));
                    plots[1][i].bars.push((name, peak));
                }
            }
        }
    }
    let view = json!({"choices":study.choices,"rows":rows});
    generated("design/buckets-products.md", &products, write)?;
    generated(
        "design/buckets-products.json",
        &format!("{}\n", json!(examples)),
        write,
    )?;
    generated("design/buckets-view.json", &format!("{view}\n"), write)?;
    generated("design/buckets-costs.md", &costs, write)?;
    generated("design/buckets-calls.md", &latency, write)?;
    let context = "One encoded row · seed 42 · three processes";
    Ok(vec![
        (
            "buckets-p95",
            panel("Warm p95 (µs)", context, false, 3, &plots[0])?,
        ),
        (
            "buckets-ram",
            panel("Peak RAM (MiB)", context, false, 2, &plots[1])?,
        ),
    ])
}
