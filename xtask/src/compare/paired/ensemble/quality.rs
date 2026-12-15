//! All arms share one export-based scoring path. Averaging losses and
//! scoring an average prediction are deliberately separate calculations.
use super::{
    super::{Labels, Targets, binary, fixtures},
    Choices, Dataset, Engine, Experiment, Fit, SEEDS, engines, exports, scoring_splits,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

impl Dataset {
    fn primary(self) -> &'static str {
        if self == Self::Airfoil {
            "rmse"
        } else {
            "log_loss"
        }
    }

    fn secondary(self) -> &'static str {
        if self == Self::Airfoil {
            "mae"
        } else {
            "brier_score"
        }
    }
}

fn score(d: Dataset, y: &Targets, values: &[f64], selected: Option<&Fit>) -> Result<Value> {
    let mut scores = fixtures::score(&y.values, values, d.classes())?;
    if let Some(f) = selected {
        f.check_loss(number(&scores, d.primary())?)?;
    }
    match d {
        Dataset::Airfoil => scores = y.sweeps.as_ref().context("missing sweeps")?.score(values)?,
        Dataset::Spam => {
            let mut extra = json!({});
            binary::diagnostics(&y.values, values, &mut extra)?;
            for key in ["average_precision", "brier_score"] {
                scores[key] = extra[key].take();
            }
        }
        Dataset::Digits => {
            let mut squared = 0.;
            for (row, &actual) in values.as_chunks::<11>().0.iter().zip(&y.values) {
                for (i, &p) in row[1..].iter().enumerate() {
                    squared += (p - f64::from(actual as usize == i)).powi(2);
                }
            }
            scores["brier_score"] = json!(squared / y.values.len() as f64);
        }
    }
    Ok(scores)
}

fn number(scores: &Value, key: &str) -> Result<f64> {
    scores[key]
        .as_f64()
        .with_context(|| format!("missing {key}"))
}

fn mean_predictions(classes: usize, members: &[Vec<f64>; 3]) -> Vec<f64> {
    let mut mean = Vec::with_capacity(members[0].len());
    for i in (0..members[0].len()).step_by(classes + 1) {
        let average = |j: usize| (members[0][j] + members[1][j] + members[2][j]) / 3.;
        if classes == 0 {
            mean.push(average(i));
        } else {
            mean.push(0.);
            let mut best = 0;
            for j in 0..classes {
                let p = average(i + 1 + j);
                mean.push(p);
                if p > mean[i + 1 + best] {
                    best = j;
                }
            }
            mean[i] = best as f64;
        }
    }
    mean
}

fn loss(row: &[f64], actual: f64) -> f64 {
    if row.len() == 1 {
        (row[0] - actual).abs()
    } else {
        -(row[actual as usize + 1] / row[1..].iter().sum::<f64>())
            .max(f64::EPSILON)
            .ln()
    }
}

fn rows(y: &Targets, classes: usize, members: &[Vec<f64>; 3], mean: &[f64]) -> Value {
    let width = classes + 1;
    let label = |i: usize| {
        y.sweeps
            .as_ref()
            .map_or_else(|| f64::from(y.values[i]), |s| s.rows[i][5])
    };
    let mut counts = [0usize; 3];
    let mut extremes = [(0, f64::INFINITY), (0, f64::NEG_INFINITY)];
    for (i, (before, after)) in members[0]
        .chunks_exact(width)
        .zip(mean.chunks_exact(width))
        .enumerate()
    {
        let change = loss(after, label(i)) - loss(before, label(i));
        counts[if change < 0. {
            0
        } else if change == 0. {
            1
        } else {
            2
        }] += 1;
        if change < extremes[0].1 {
            extremes[0] = (i, change);
        }
        if change > extremes[1].1 {
            extremes[1] = (i, change);
        }
    }
    let example = |i: usize| {
        let range = i * width..(i + 1) * width;
        json!({"row":i+1,"actual":label(i),"members":members.each_ref().map(|m| &m[range.clone()]),
            "mean":&mean[range.clone()]})
    };
    json!({"lower":counts[0],"tie":counts[1],"higher":counts[2],
        "first":example(0),"best_change":example(extremes[0].0),"worst_change":example(extremes[1].0)})
}

fn costs(fits: [&Fit; 3]) -> Value {
    let mut model_bytes = 0u64;
    let mut total = 0.;
    let mut peak = Some(0u64);
    let records = fits.map(|f| {
        model_bytes += f.model_bytes;
        total += f.process.wall_seconds;
        peak = peak.zip(f.process.peak_rss_bytes).map(|(a, b)| a.max(b));
        let exports: BTreeMap<_, _> = f.exports.iter().map(|(k, e)| (k, &e.process)).collect();
        json!({"seed":f.case.seed,"selected":f.selected,"epochs":f.validation_loss.len(),
            "model_bytes":f.model_bytes,"fit":f.process,"exports":exports})
    });
    json!({"members":records,"model_bytes":model_bytes,"fit_seconds":total,"max_fit_peak_bytes":peak})
}

fn comparison(
    ex: &Experiment,
    split: &str,
    y: &Targets,
    fits: [&Fit; 3],
    data: &BTreeMap<&str, Vec<u8>>,
) -> Result<(Value, bool)> {
    let d = ex.dataset;
    let classes = d.classes();
    let read = |id: &str| {
        exports::predictions(
            data.get(id).context("missing CSV")?,
            y.values.len(),
            classes,
        )
    };
    let ids = fits.map(|f| f.exports[split].csv_sha256.as_str());
    let [a, b, c] = ids.map(read);
    let vectors = [a?, b?, c?];
    let mut scores = Vec::new();
    for (p, f) in vectors.iter().zip(fits) {
        scores.push(score(d, y, p, (split == "validation").then_some(f))?);
    }
    let mean = mean_predictions(classes, &vectors);
    if fits[0].case.engine == Engine::TabRivet {
        let csv = read(&ex.means[split].csv_sha256)?;
        ensure!(
            csv.iter()
                .map(|v| v.to_bits())
                .eq(mean.iter().map(|v| v.to_bits())),
            "{d:?} {split}: ensemble prediction differs from individual exports"
        );
    }
    let result = score(d, y, &mean, None)?;
    let base = number(&scores[0], d.primary())?;
    let after = number(&result, d.primary())?;
    ensure!(base > 0., "undefined percentage");
    let pass = after <= 0.99 * base
        && number(&result, d.secondary())? <= number(&scores[0], d.secondary())?;
    let mut deltas = Vec::new();
    for member in &scores {
        let mut delta = json!({});
        for k in result.as_object().context("expected scores")?.keys() {
            delta[k] = json!(number(&result, k)? - number(member, k)?);
        }
        deltas.push(delta);
    }
    let individual = scores
        .iter()
        .map(|s| number(s, d.primary()))
        .collect::<Result<Vec<_>>>()?;
    Ok((
        json!({"members":scores,"mean":result,"deltas":deltas,
        "mean_member_loss":individual.iter().sum::<f64>()/3.,
        "primary_percent":100.*(after-base)/base, "passes":pass,
        "distinct_exports":ids.into_iter().collect::<std::collections::BTreeSet<_>>().len(),
        "rows":rows(y,classes,&vectors,&mean)}),
        pass,
    ))
}

pub(super) fn analyze(
    ex: &Experiment,
    data: &BTreeMap<&str, Vec<u8>>,
    labels: &Labels,
    trees: bool,
    test: bool,
) -> Result<(Value, Choices)> {
    let d = ex.dataset;
    let mut choices = Choices::default();
    let mut methods = Vec::new();
    for engine in engines(trees) {
        let fits = ex.members(engine)?;
        let mut record = json!({"engine":engine,"costs":costs(fits)});
        for split in scoring_splits(test) {
            let (value, pass) = comparison(ex, split, &labels[split], fits, data)?;
            record[split] = value;
            if split == "validation" {
                match engine {
                    Engine::TabRivet => choices.native = pass,
                    Engine::XGBoost => choices.trees = Some(pass),
                }
                record["selected_mean"] = json!(pass);
            } else {
                record["recommend_mean"] = json!(pass && record["selected_mean"] == true);
            }
        }
        methods.push(record);
    }
    let exports: BTreeMap<_, _> = ex.means.iter().map(|(k, e)| (k, &e.process)).collect();
    Ok((
        json!({"dataset":d,"primary":d.primary(),"secondary":d.secondary(),"seeds":SEEDS,
        "methods":methods,"mean_exports":exports}),
        choices,
    ))
}

pub(super) fn print(report: &Value) -> Result<()> {
    println!(
        "Three fits [42, 7, 123] · seed 42 → mean prediction · loss, wall time and peak RAM ↓"
    );
    for ex in report["datasets"].as_array().context("datasets")? {
        let name = ex["dataset"].as_str().context("name")?;
        let primary = ex["primary"].as_str().context("metric")?;
        for method in ex["methods"].as_array().context("methods")? {
            let engine = method["engine"].as_str().context("engine")?;
            for split in scoring_splits(report["include_test"] == true) {
                let v = &method[split];
                let option = if split == "validation" {
                    "selected_mean"
                } else {
                    "recommend_mean"
                };
                println!(
                    "{name} · {engine} · {split} {primary} {:.6} → {:.6} ({:+.2}%) · mean of losses {:.6} · {option}: {}",
                    number(&v["members"][0], primary)?,
                    number(&v["mean"], primary)?,
                    number(v, "primary_percent")?,
                    number(v, "mean_member_loss")?,
                    method[option]
                );
            }
        }
        for w in ex["serving"].as_array().context("timings")? {
            for mode in ["resident", "stream"] {
                let p = &w[mode];
                let peak = |m: &Value| {
                    m["peak_mib"]
                        .as_f64()
                        .map_or("—".to_owned(), |v| format!("{v:.3}"))
                };
                println!(
                    "  {} rows · {mode} · wall {:.2} → {:.2} ms · paired Δ {:+.2} ms · peak {} → {} MiB",
                    w["rows"],
                    number(&p["before"], "wall_ms")?,
                    number(&p["after"], "wall_ms")?,
                    number(&p["delta"], "wall_ms")?,
                    peak(&p["before"]),
                    peak(&p["after"])
                );
            }
        }
    }
    Ok(())
}
