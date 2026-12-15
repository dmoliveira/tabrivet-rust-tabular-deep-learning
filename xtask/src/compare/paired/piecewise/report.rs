//! Validation chooses. A separate rule asks whether to recommend that choice.
//! Pool the three scores, never the predictions or request durations.
use super::{
    Case, DESIGNS, Dataset, Encoding, Engine, Experiment, Fit, Score, Study, Timing, engines,
    scoring_splits, serve, spill,
};
use crate::compare::report::median;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

const MIB: f64 = 1_048_576.;

fn mean(d: Dataset, fits: [&Fit; 3], split: &str) -> Score {
    d.metrics()
        .iter()
        .map(|&k| {
            let total: f64 = fits.iter().map(|f| f.exports[split].score[k]).sum();
            (k.to_owned(), total / 3.)
        })
        .collect()
}

fn difference(a: &Score, b: &Score) -> Score {
    a.iter().map(|(k, &v)| (k.clone(), v - b[k])).collect()
}

fn cost(runs: [&Timing; 3]) -> Value {
    let peak = runs
        .iter()
        .map(|r| r.peak_rss_bytes)
        .collect::<Option<Vec<_>>>()
        .map(|mut peaks| {
            peaks.sort_unstable();
            peaks[1]
        });
    json!({"wall_ms":median(&mut runs.map(|r| 1000. * r.wall_seconds)),
        "peak_rss_bytes":peak, "peak_rss_mib":peak.map(|n| n as f64 / MIB)})
}

fn decision(ex: &Experiment, engine: Engine, encoding: Encoding, test: bool) -> Result<Value> {
    let Some(pad) = encoding.control().filter(|_| test) else {
        return Ok(Value::Null);
    };
    let d = ex.dataset;
    let primary = d.metrics()[0];
    let secondary = d.metrics()[1];
    let ramps = ex.paired(engine, encoding)?;
    let base = ex.paired(engine, Encoding::Scalar)?;
    let scores = mean(d, ramps, "test");
    let scalar = mean(d, base, "test");
    let chosen = ex.choices[&engine] == encoding;
    let improved = ramps
        .iter()
        .zip(base)
        .filter(|(f, b)| f.exports["test"].score[primary] < b.exports["test"].score[primary])
        .count();
    let one_percent = scores[primary] <= scalar[primary] * 0.99;
    let secondary_ok = if d == Dataset::Bank {
        scores[secondary] >= scalar[secondary]
    } else {
        scores[secondary] <= scalar[secondary]
    };
    let delta_pad = if engine == Engine::TabRivet {
        Some(scores[primary] - mean(d, ex.paired(engine, pad)?, "test")[primary])
    } else {
        None
    };
    let recommend = chosen
        && improved == 3
        && one_percent
        && secondary_ok
        && delta_pad.is_none_or(|delta| delta < 0.);
    Ok(json!({
        "chosen":chosen, "improved_seeds":improved, "at_least_one_percent":one_percent,
        "secondary_ok":secondary_ok, "primary_minus_pad":delta_pad, "recommend":recommend
    }))
}

fn result(ex: &Experiment, case: Case, test: bool, trials: &[serve::Trial<Case>]) -> Result<Value> {
    let (d, e, engine) = (case.dataset, case.encoding, case.engine);
    let fits = ex.paired(engine, e)?;
    let base = ex.paired(engine, Encoding::Scalar)?;
    let design = &ex.designs[&e];
    let mut sizes = fits.map(|f| f.model_bytes);
    sizes.sort_unstable();
    let runs = trials.iter().filter(|t| t.case == case).collect::<Vec<_>>();
    ensure!(runs.len() == 3, "expected three timing processes");
    let serving = serve::summary(trials, case);
    let mut row = json!({
        "encoding":e, "inputs":design.inputs, "model_bytes":sizes[1],
        "fit":cost(fits.map(|f| &f.process)),
        "serving":{"p50_us":serving.p50, "p95_us":serving.p95, "p99_us":serving.p99,
            "calls_per_second":serving.rate, "peak_rss_bytes":serving.peak,
            "peak_rss_mib":serving.peak.map(|n| n as f64 / MIB),
            "max_error":serving.error, "rounds":runs},
        "decision":decision(ex, engine, e, test)?
    });
    if engine == Engine::TabRivet {
        row["parameters"] = json!(design.parameters);
        row["buffers"] = design.buffers.clone();
        row["piecewise_spill_bytes"] = json!(design.piecewise_spill_bytes);
    }
    if e.bins().is_some() {
        row["edges"] = design.profile["piecewise_edges"][0]["edges"].clone();
    }
    let mut seeds = fits.map(|f| {
        json!({"seed":f.case.seed,"selected":f.selected,
        "model_bytes":f.model_bytes,"fit":f.process})
    });
    for split in scoring_splits(test) {
        let scores = mean(d, fits, split);
        let scalar = mean(d, base, split);
        let key = d.metrics()[0];
        let export = format!("{split}_export");
        row[&export] = cost(fits.map(|f| &f.exports[split].process));
        row[split] = json!({"mean":scores, "minus_scalar":difference(&scores, &scalar),
            "primary_change_percent":100. * (scores[key] / scalar[key] - 1.)});
        for ((seed, fit), reference) in seeds.iter_mut().zip(fits).zip(base) {
            let result = &fit.exports[split];
            seed[split] = json!({"score":result.score, "minus_scalar":
                difference(&result.score, &reference.exports[split].score)});
            seed[&export] = json!(result.process);
        }
    }
    row["seeds"] = json!(seeds);
    Ok(row)
}

pub(super) fn summary(study: &Study, trees: bool, trials: &[serve::Trial<Case>]) -> Result<Value> {
    let mut experiments = Vec::new();
    let mut fits = 0;
    let mut rows = 0;
    for ex in &study.experiments {
        let d = ex.dataset;
        fits += ex.fits.len();
        let inputs = &ex.designs[&Encoding::Scalar].splits;
        for split in scoring_splits(study.include_test) {
            rows +=
                ex.fits.len() as u64 * inputs[split]["rows"].as_u64().context("missing rows")?;
        }
        let mut methods = Vec::new();
        for engine in engines(trees) {
            let mut designs = Vec::new();
            for encoding in DESIGNS {
                if engine == Engine::XGBoost && encoding.pads() != 0 {
                    continue;
                }
                let case = Case {
                    dataset: d,
                    encoding,
                    engine,
                    seed: 42,
                };
                designs.push(result(ex, case, study.include_test, trials)?);
            }
            let recommend = designs
                .iter()
                .find(|r| r["decision"]["recommend"] == true)
                .map(|row| row["encoding"].clone());
            methods.push(json!({"engine":engine, "selected":ex.choices[&engine],
                "recommended_ramp":recommend, "designs":designs}));
        }
        experiments.push(json!({"dataset":d, "feature":d.features().last(),
            "metrics":d.metrics(), "inputs":inputs, "engines":methods}));
    }
    Ok(json!({"experiments":experiments, "fits":fits,
        "exports":fits * (1+usize::from(study.include_test)), "prediction_rows":rows,
        "include_test":study.include_test, "selection_sha256":study.selection_sha256,
        "serving_processes":trials.len(), "timed_calls":serve::N*trials.len(),
        "spill":study.spill.medians}))
}

pub(super) fn print(report: &Value) -> Result<()> {
    println!(
        "{} fits · {} exports · {} predictions · {} fresh serving processes · {} timed calls",
        report["fits"],
        report["exports"],
        report["prediction_rows"],
        report["serving_processes"],
        report["timed_calls"]
    );
    let test = report["include_test"] == true;
    let format_peak = |p: &Value| p.as_f64().map_or_else(|| "—".into(), |x| format!("{x:.3}"));
    for ex in report["experiments"].as_array().unwrap() {
        let keys = ex["metrics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_str().unwrap())
            .collect::<Vec<_>>();
        println!(
            "\n{} · {} · validation {} ↓",
            ex["dataset"].as_str().unwrap(),
            ex["feature"].as_str().unwrap(),
            keys[0]
        );
        let metrics = keys
            .iter()
            .map(|k| {
                format!(
                    "{k} {}",
                    if matches!(*k, "average_precision" | "roc_auc") {
                        "↑"
                    } else {
                        "↓"
                    }
                )
            })
            .collect::<Vec<_>>()
            .join(" / ");
        println!("Means over 42, 7, 123: {metrics} · median time and peak resident MiB ↓");
        for group in ex["engines"].as_array().unwrap() {
            let recommendation = if test {
                group["recommended_ramp"].as_str().unwrap_or("none")
            } else {
                "not assessed (validation only)"
            };
            println!(
                "{} · selected {} · recommended ramp: {recommendation}",
                group["engine"].as_str().unwrap(),
                group["selected"].as_str().unwrap()
            );
            for r in group["designs"].as_array().unwrap() {
                let name = r["encoding"].as_str().unwrap();
                let show = |s: &str| {
                    keys.iter()
                        .map(|&k| format!("{:.6}", r[s]["mean"][k].as_f64().unwrap()))
                        .collect::<Vec<_>>()
                        .join(" / ")
                };
                print!(
                    "  {name} · {} inputs · validation {}",
                    r["inputs"],
                    show("validation")
                );
                if test {
                    let deltas = r["seeds"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|seed| {
                            format!(
                                "{:+.6}",
                                seed["test"]["minus_scalar"][keys[0]].as_f64().unwrap()
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(" / ");
                    print!(" · test {} · Δ vs Scalar {deltas}", show("test"));
                    if let Some(delta) = r["decision"]["primary_minus_pad"].as_f64() {
                        print!(" · mean Δ vs Pad {delta:+.6}");
                    }
                }
                println!();
                for key in std::iter::once("fit".to_owned())
                    .chain(scoring_splits(test).map(|s| format!("{s}_export")))
                {
                    let t = &r[&key];
                    print!(
                        "    {key} {:.2} ms / {} MiB",
                        t["wall_ms"].as_f64().unwrap(),
                        format_peak(&t["peak_rss_mib"])
                    );
                }
                let s = &r["serving"];
                println!(
                    "\n    {} bytes · encoded p50/p95/p99 ↓ {}/{}/{} µs · {} calls/s ↑ · {} MiB",
                    r["model_bytes"],
                    s["p50_us"],
                    s["p95_us"],
                    s["p99_us"],
                    s["calls_per_second"],
                    format_peak(&s["peak_rss_mib"])
                );
            }
        }
    }
    spill::Spill::print(&report["spill"]);
    Ok(())
}
