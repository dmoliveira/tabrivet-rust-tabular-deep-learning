//! Recompute the checked-in paired summaries or a local raw run.
mod stats;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use stats::MEASURES;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct Manifest {
    split: String,
    trials: u64,
    warmup: u64,
    batches: Vec<(u64, u64)>,
    workers_sha256: BTreeMap<String, String>,
    pairs: Vec<Value>,
    xgboost: String,
    #[serde(default)]
    archived_xgboost: bool,
    cgroup: Option<Value>,
}

type Row = HashMap<String, String>;
type Key = (String, u64, String);

fn read(path: &Path) -> Result<Vec<Row>> {
    let mut reader = csv::Reader::from_path(path)?;
    let header = reader.headers()?;
    let extra = if path
        .file_name()
        .and_then(|p| p.to_str())
        .is_some_and(|p| p.ends_with("summary.csv"))
    {
        &["processes", "samples", "min_p99_us", "max_p99_us"][..]
    } else {
        &[
            "seed",
            "trial",
            "calls",
            "warmup",
            "wall_ns",
            "selected_round_or_epoch",
            "max_abs_error",
        ][..]
    };
    for field in ["task", "batch", "model"]
        .into_iter()
        .chain(MEASURES.iter().chain(extra).copied())
    {
        ensure!(
            header.iter().filter(|s| *s == field).count() == 1,
            "missing or duplicate {field} in {}",
            path.display()
        );
    }
    Ok(reader.deserialize().collect::<csv::Result<_>>()?)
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
            && (1..=100).contains(&meta.trials)
            && meta.warmup == 50
            && meta.xgboost == "3.4.1"
            && !meta.pairs.is_empty()
            && meta.pairs.len() <= 9
            && !meta.batches.is_empty()
            && meta.batches.len() <= 1024
            && meta.workers_sha256.iter().all(|(name, hash)| matches!(
                name.as_str(),
                "TabRivet" | "XGBoost" | "Standalone" | "Previous"
            ) && hash.len() == 64
                && hash.bytes().all(|b| b.is_ascii_hexdigit()))
            && meta.workers_sha256.contains_key("TabRivet")
            && meta.workers_sha256.contains_key("XGBoost") != meta.archived_xgboost,
        "expected paired validation measurements"
    );
    if meta.archived_xgboost {
        let reference: Manifest =
            serde_json::from_str(include_str!("../results/native-response-2026-12-13.json"))?;
        ensure!(
            meta.xgboost == reference.xgboost,
            "wrong XGBoost reference version"
        );
        for p in &meta.pairs {
            ensure!(
                reference.pairs.iter().any(|r| r["task"] == p["task"]
                    && r["seed"] == p["seed"]
                    && r["sha256"]["input.f32"] == p["sha256"]["input.f32"]
                    && r["XGBoost"] == p["XGBoost"]
                    && r["quality"]["XGBoost"] == p["quality"]["XGBoost"]),
                "mismatched archived XGBoost reference"
            );
        }
    }
    let mut expected = BTreeMap::new();
    let mut seeds = BTreeMap::<&str, BTreeSet<u64>>::new();
    for pair in &meta.pairs {
        let task = pair["task"].as_str().context("missing task")?;
        let seed = pair["seed"].as_u64().context("missing seed")?;
        let (classes, rows, last) = match task {
            "binary" => (2, 30, 42),
            "multiclass" => (3, 30, 42),
            "regression" => (0, 2208, 2026),
            _ => anyhow::bail!("unexpected task {task}"),
        };
        ensure!(
            pair["classes"] == classes
                && pair["rows"] == rows
                && [7, 41, last].contains(&seed)
                && seeds.entry(task).or_default().insert(seed),
            "invalid pair: {task} {seed}"
        );
        for trial in 1..=meta.trials {
            for &(batch, calls) in &meta.batches {
                ensure!(
                    (1..=1024).contains(&batch) && (1..=1_000_000).contains(&calls),
                    "bad batch configuration"
                );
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
    ensure!(seeds.values().all(|set| set.len() == 3), "missing seed");
    let (mut requests, mut examples) = (0, 0);
    for row in rows {
        let rss = &row["peak_rss_bytes"];
        ensure!(
            rss.is_empty() || rss.parse::<u64>().is_ok_and(|n| n > 0),
            "expected a positive peak RSS in bytes or an unavailable counter"
        );
        if let Some(settings) = &meta.cgroup {
            ensure!(
                settings["limit_bytes"] == 64 << 20
                    && settings["swap_bytes"] == 0
                    && settings["cpus"] == 1
                    && number(row, "peak_cgroup_bytes")? > 0.
                    && number(row, "oom")? == 0.
                    && number(row, "oom_kill")? == 0.,
                "invalid memory measurement"
            );
        }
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

fn check_samples(path: &Path, rows: &[Row]) -> Result<()> {
    let reader = flate2::read::MultiGzDecoder::new(File::open(path)?);
    let mut lines = BufReader::new(reader).lines();
    for row in rows {
        let mut raw: stats::Samples =
            serde_json::from_str(&lines.next().context("missing raw samples")??)?;
        ensure!(
            raw.task == row["task"]
                && raw.model == row["model"]
                && raw.trial == row["trial"].parse::<u64>()?
                && raw.seed == row["seed"].parse::<u64>()?
                && raw.batch == row["batch"].parse::<u64>()?
                && raw.ns.len() == row["calls"].parse::<usize>()?,
            "raw sample identity or count differs"
        );
        for (k, expected) in raw.stats(row["wall_ns"].parse()?)? {
            let tolerance = if k == "mean_us" {
                0.00050001
            } else if k.ends_with("_per_second") {
                0.00500001
            } else {
                0.
            };
            ensure!(
                (number(row, k)? - expected).abs() <= tolerance,
                "raw samples disagree on {k}"
            );
        }
    }
    ensure!(lines.next().is_none(), "unexpected extra samples");
    Ok(())
}

// Re-read the bundled files with the inference-only library. The comparison
// CSV for Bookshelf is unlabeled. Other recipes use validation.
fn check_category_shifts(dir: &Path) -> Result<()> {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let archive: Value =
        serde_json::from_reader(File::open(dir.join("native-category-shift.json"))?)?;
    let runs = archive["runs"]
        .as_array()
        .context("missing category scans")?;
    let recipes = [
        "shelf/recommend",
        "cars/classifier",
        "maintenance/classifier",
        "abalone/regression",
        "restaurants/ranking",
        "mpg/regression",
        "bikes/poisson",
        "msnbc/next",
    ];
    ensure!(runs.len() == recipes.len(), "expected eight category scans");
    let mut columns = 0;
    for recipe in recipes {
        let saved = runs
            .iter()
            .find(|run| run["recipe"] == recipe)
            .with_context(|| format!("missing category scan for {recipe}"))?;
        let config = tabrivet::Config::load(&examples.join(format!("{recipe}.yaml")))?;
        let incoming = if recipe == "shelf/recommend" {
            ensure!(
                saved["compare"] == "examples/shelf/candidates.csv",
                "expected shelf candidates"
            );
            examples.join("shelf/candidates.csv")
        } else {
            ensure!(
                saved["compare"].is_null(),
                "expected validation for {recipe}"
            );
            config.data.validation
        };
        let report =
            tabrivet::data::describe_csv(&config.schema, &config.data.train, &incoming, &[])?;
        let shifts = report
            .categorical
            .iter()
            .map(|c| (&c.name, &c.shift))
            .collect::<BTreeMap<_, _>>();
        ensure!(
            serde_json::to_value(report.train)? == saved["train"]
                && serde_json::to_value(report.comparison)? == saved["comparison"]
                && serde_json::to_value(&shifts)? == saved["shift"],
            "inputs or category shifts changed for {recipe}"
        );
        columns += shifts.len();
    }
    ensure!(columns == 32, "incomplete category measurements");
    println!(
        "Category shift: verified raw and encoded TV and largest changes for {columns} inputs across eight recipes."
    );
    Ok(())
}

#[derive(clap::Parser)]
struct Args {
    /// Run directory containing raw samples. Omit to verify the published records.
    directory: Option<PathBuf>,
}

fn main() -> Result<()> {
    use clap::Parser;
    if let Some(dir) = Args::parse().directory {
        let meta = serde_json::from_reader(File::open(dir.join("manifest.json"))?)?;
        let rows = read(&dir.join("timings.csv"))?;
        let (calls, examples) = check_processes(&meta, &rows)?;
        check_summary(&rows, read(&dir.join("summary.csv"))?)?;
        check_samples(&dir.join("samples.jsonl.gz"), &rows)?;
        println!(
            "Verified {} processes, {calls} requests and {examples} rows, including raw samples",
            rows.len()
        );
        return Ok(());
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/results");
    check_category_shifts(&dir)?;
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
