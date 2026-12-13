//! Recompute the checked-in paired summaries without a Python environment.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::File,
    path::Path,
};

const MEASURES: &[&str] = &[
    "mean_us",
    "p50_us",
    "p90_us",
    "p95_us",
    "p99_us",
    "p999_us",
    "max_us",
    "calls_per_second",
    "rows_per_second",
    "load_us",
    "first_us",
    "model_bytes",
    "peak_rss_bytes",
];

#[derive(Deserialize)]
struct Manifest {
    split: String,
    trials: u64,
    warmup: u64,
    batches: Vec<(u64, u64)>,
    workers_sha256: BTreeMap<String, String>,
    pairs: Vec<Value>,
    xgboost: String,
}

type Row = HashMap<String, String>;
type Key = (String, u64, String);

fn read(path: &Path) -> Result<Vec<Row>> {
    Ok(csv::Reader::from_path(path)?
        .deserialize()
        .collect::<csv::Result<_>>()?)
}

fn number(row: &Row, name: &str) -> Result<f64> {
    let n = row
        .get(name)
        .with_context(|| format!("missing {name}"))?
        .parse::<f64>()?;
    ensure!(n.is_finite() && n >= 0., "invalid {name}");
    Ok(n)
}

fn key(row: &Row) -> Result<Key> {
    Ok((
        row["task"].clone(),
        row["batch"].parse()?,
        row["model"].clone(),
    ))
}

fn check_summary(records: &[Row], summary: Vec<Row>) -> Result<()> {
    let mut groups: BTreeMap<Key, Vec<&Row>> = BTreeMap::new();
    for row in records {
        groups.entry(key(row)?).or_default().push(row);
    }
    for row in summary {
        let id = key(&row)?;
        let group = groups
            .remove(&id)
            .context("duplicate or unexpected summary")?;
        let calls: u64 = group
            .iter()
            .map(|r| r["calls"].parse::<u64>())
            .sum::<Result<_, _>>()?;
        ensure!(
            row["processes"] == group.len().to_string() && row["samples"] == calls.to_string(),
            "wrong sample counts for {id:?}"
        );
        for &name in MEASURES {
            if group.iter().any(|r| r[name].is_empty()) {
                ensure!(row[name].is_empty(), "unexpected {name} for {id:?}");
                continue;
            }
            let mut values = group
                .iter()
                .map(|r| number(r, name))
                .collect::<Result<Vec<_>>>()?;
            values.sort_unstable_by(f64::total_cmp);
            let n = values.len();
            let median = (values[(n - 1) / 2] + values[n / 2]) / 2.;
            ensure!(
                number(&row, name)? == median,
                "incorrect median {name} for {id:?}"
            );
            if name == "p99_us" {
                ensure!(
                    number(&row, "min_p99_us")? == values[0]
                        && number(&row, "max_p99_us")? == values[n - 1],
                    "incorrect p99 range for {id:?}"
                );
            }
        }
    }
    ensure!(groups.is_empty(), "missing process summaries");
    Ok(())
}

fn check_processes(meta: &Manifest, rows: &[Row]) -> Result<(u64, u64)> {
    ensure!(
        meta.split == "validation"
            && meta.trials > 0
            && ["TabRivet", "XGBoost"]
                .iter()
                .all(|name| meta.workers_sha256.contains_key(*name)),
        "expected paired validation measurements"
    );
    let mut expected = BTreeMap::new();
    for pair in &meta.pairs {
        let task = pair["task"].as_str().context("missing task")?;
        let seed = pair["seed"].as_u64().context("missing seed")?;
        for trial in 1..=meta.trials {
            for &(batch, calls) in &meta.batches {
                for model in meta.workers_sha256.keys() {
                    let id = (task, seed, trial, batch, model.as_str());
                    ensure!(
                        expected.insert(id, (pair, calls)).is_none(),
                        "duplicate pair"
                    );
                }
            }
        }
    }
    let (mut requests, mut examples) = (0, 0);
    for row in rows {
        let batch = row["batch"].parse::<u64>()?;
        let model = row["model"].as_str();
        let id = (
            row["task"].as_str(),
            row["seed"].parse()?,
            row["trial"].parse()?,
            batch,
            model,
        );
        let (pair, calls) = expected
            .remove(&id)
            .with_context(|| format!("unexpected process {id:?}"))?;
        let selected = if model == "XGBoost" {
            "XGBoost"
        } else {
            "TabRivet"
        };
        let tolerance = if pair["classes"] == 0 { 1e-3 } else { 2e-6 };
        ensure!(
            row["calls"] == calls.to_string()
                && row["warmup"] == meta.warmup.to_string()
                && row["selected_round_or_epoch"].parse::<u64>()? == pair[selected]
                && number(row, "max_abs_error")? <= tolerance,
            "fit or output mismatch: {id:?}"
        );
        let mut previous = 0.;
        for name in ["p50_us", "p90_us", "p95_us", "p99_us", "p999_us", "max_us"] {
            if name == "p999_us" && calls < 10_000 {
                ensure!(row[name].is_empty(), "too few requests for p99.9");
                continue;
            }
            let value = number(row, name)?;
            ensure!(value >= previous, "unordered percentiles: {id:?}");
            previous = value;
        }
        let wall = number(row, "wall_ns")?;
        for (name, units) in [("calls_per_second", 1), ("rows_per_second", batch)] {
            let rate = (calls * units) as f64 * 1e9 / wall;
            ensure!(
                (number(row, name)? - rate).abs() <= 0.0050001,
                "wrong {name}: {id:?}"
            );
        }
        requests += calls;
        examples += batch * calls;
    }
    ensure!(expected.is_empty() && requests > 0, "incomplete comparison");
    Ok((requests, examples))
}

fn check_memory(meta: &Manifest, memory: Value) -> Result<()> {
    ensure!(
        memory["split"] == meta.split
            && memory["xgboost"] == meta.xgboost
            && memory["cpus"] == 1
            && memory["memory_limit_bytes"] == 64 << 20
            && memory["swap_bytes"] == 0
            && memory["warmup"] == meta.warmup
            && memory["batch"] == 512
            && memory["calls"] == 2000,
        "wrong container settings"
    );
    let mut expected = BTreeSet::new();
    for pair in meta.pairs.iter().filter(|p| p["task"] == "regression") {
        for (model, file) in [("Standalone", "best.safetensors"), ("XGBoost", "trees.ubj")] {
            let hash = |name: &str| pair["sha256"][name].as_str().context("missing pair digest");
            expected.insert((
                pair["seed"].as_u64(),
                model,
                hash(file)?,
                hash("input.f32")?,
            ));
        }
    }
    ensure!(!expected.is_empty(), "missing regression pairs");
    for run in memory["results"]
        .as_array()
        .context("missing container results")?
    {
        let id = (
            run["seed"].as_u64(),
            run["model"].as_str().context("model")?,
            run["model_sha256"].as_str().context("model hash")?,
            run["input_sha256"].as_str().context("input hash")?,
        );
        ensure!(
            expected.remove(&id)
                && (1..=64 << 20)
                    .contains(&run["peak_cgroup_bytes"].as_u64().context("peak memory")?)
                && run["memory_events"]["oom"] == 0
                && run["memory_events"]["oom_kill"] == 0
                && (0.0..=1e-3)
                    .contains(&run["max_abs_error"].as_f64().context("prediction error")?),
            "invalid container measurement"
        );
    }
    ensure!(expected.is_empty(), "missing container measurements");
    Ok(())
}

fn main() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/results");
    for prefix in ["response", "native-response"] {
        let stem = format!("{prefix}-2026-12-13");
        let meta: Manifest =
            serde_json::from_reader(File::open(dir.join(format!("{stem}.json")))?)?;
        let rows = read(&dir.join(format!("{stem}.csv")))?;
        let (calls, examples) = check_processes(&meta, &rows)?;
        check_summary(&rows, read(&dir.join(format!("{stem}-summary.csv")))?)?;
        if prefix == "response" {
            let file = File::open(dir.join("limited-inference-2026-12-13.json"))?;
            check_memory(&meta, serde_json::from_reader(file)?)?;
        }
        println!(
            "{stem}: verified {} processes, {calls} requests and {examples} rows",
            rows.len()
        );
    }
    Ok(())
}
