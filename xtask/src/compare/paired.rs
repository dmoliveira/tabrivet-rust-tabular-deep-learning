//! Paired quality runs. Only validation selects checkpoints; replay needs
//! the example files and prediction trace, not either training executable.
pub(super) mod binary;
pub(crate) mod buckets;
pub(crate) mod ensemble;
mod exports;
mod fit;
pub(crate) mod folds;
pub(crate) mod grid;
pub(crate) mod noise;
pub(crate) mod piecewise;
pub(crate) mod ranking;
mod records;
mod schedule;
pub(crate) mod score_folds;
pub(crate) mod sections;
mod serve;
pub(crate) mod time_folds;

use super::{Worker, digest, fixtures, invoke, read_json, save, seeded_text, valid_hash};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

pub(super) const SEEDS: [u64; 3] = [42, 7, 123];

fn engines(trees: bool) -> impl Iterator<Item = fit::Engine> {
    std::iter::once(fit::Engine::TabRivet).chain(trees.then_some(fit::Engine::XGBoost))
}

fn scoring_splits(test: bool) -> impl Iterator<Item = &'static str> {
    std::iter::once("validation").chain(test.then_some("test"))
}

/// Independent check of training-only population scales for fully observed columns.
#[derive(Serialize)]
struct Scale {
    mean: f64,
    std: f64,
}

fn scale(values: &[f32]) -> Scale {
    let (mut mean, mut squares) = (0., 0.);
    for (i, &value) in values.iter().enumerate() {
        let x = f64::from(value);
        let delta = x - mean;
        mean += delta / (i + 1) as f64;
        squares += delta * (x - mean);
    }
    let std = (squares / values.len() as f64).sqrt();
    Scale {
        mean,
        std: if std == 0. { 1. } else { std },
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Suite {
    name: &'static str,
    audited: &'static str,
    pub(super) cases: &'static [(&'static str, &'static str, usize)],
}

pub(crate) const SIGNALS: Suite = Suite {
    name: "signals",
    audited: "54ed399720feb876b8386af32bc18c43e3204210afdeae904be77f7e6353419e",
    cases: &[
        ("energy", "forecast.yaml", 0),
        ("motion", "classifier.yaml", 6),
    ],
};

pub(crate) const REVIEW: Suite = Suite {
    name: "review",
    audited: "e1270aa196f3814ab31c23528b280c1e0cd49923d33121b7fa6c9821f86f8b19",
    cases: &[
        ("spam", "classifier.yaml", 2),
        ("bank", "classifier.yaml", 2),
    ],
};

impl Suite {
    fn validation_grid(self) -> bool {
        self.name == grid::GRID.name || self.name == noise::GRID.name
    }

    fn manifest(self) -> String {
        format!("native-{}.json", self.name)
    }

    fn trace(self) -> String {
        format!("{}.jsonl.gz", self.name)
    }
}

#[derive(clap::Args)]
pub struct Args {
    /// Official XGBoost 3.4.1 library. Omit for TabRivet alone.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Score the held-out rows with the validation-selected models.
    #[arg(long)]
    include_test: bool,
    /// Run one dataset in this comparison.
    #[arg(long)]
    dataset: Option<String>,
    /// Replay saved predictions instead of fitting (default: benchmarks/results).
    #[arg(long, num_args = 0..=1, default_missing_value = "benchmarks/results", conflicts_with_all = ["dataset", "include_test", "xgboost"])]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Trace {
    pub dataset: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    pub seed: u64,
    pub method: String,
    pub predictions: BTreeMap<String, Vec<f64>>,
    /// Derived from the same sorted scores as AP during replay.
    #[serde(skip)]
    pub review: BTreeMap<String, binary::Review>,
}

struct Targets {
    values: Vec<f32>,
    sweeps: Option<noise::Sweeps>,
}
type Labels = BTreeMap<String, Targets>;

fn files(test: bool) -> impl Iterator<Item = &'static str> {
    ["train.csv", "validation.csv"]
        .into_iter()
        .chain(test.then_some("test.csv"))
}

fn variant(recipe: &str) -> Option<&str> {
    (!matches!(recipe, "classifier.yaml" | "forecast.yaml")).then_some(recipe)
}

fn config(name: &str, recipe: &str) -> Result<String> {
    let source = Path::new("examples").join(name);
    if variant(recipe).is_some() && matches!(name, "spam" | "bank") {
        grid::config(
            name,
            recipe,
            &fs::read_to_string(source.join("classifier.yaml"))?,
        )
    } else {
        Ok(fs::read_to_string(source.join(recipe))?)
    }
}

fn matrix_path(dir: &Path, split: &str) -> PathBuf {
    let stem = if split == "validation" {
        "input"
    } else {
        split
    };
    dir.join(format!("{stem}.f32"))
}

impl Trace {
    fn score(&mut self, labels: &Labels, classes: usize) -> Result<Value> {
        ensure!(self.predictions.len() + 1 == labels.len());
        let mut scores = json!({});
        for (split, y) in labels {
            if split != "train" {
                let p = self.predictions.get(split).context("missing predictions")?;
                scores[split] = match &y.sweeps {
                    Some(sweeps) => sweeps.score(p)?,
                    None => fixtures::score(&y.values, p, classes)?,
                };
                if classes == 2 {
                    let review = binary::diagnostics(&y.values, p, &mut scores[split])?;
                    self.review.insert(split.clone(), review);
                }
            }
        }
        Ok(scores)
    }

    fn save(&mut self, trace: &mut impl Write, labels: &Labels, classes: usize) -> Result<Value> {
        let scores = self.score(labels, classes)?;
        serde_json::to_writer(&mut *trace, self)?;
        trace.write_all(b"\n")?;
        Ok(scores)
    }
}

fn inputs(base: &Path, test: bool, target: &str) -> Result<(Value, Labels)> {
    input_bytes(test, target, |split| {
        let path = base.join(format!("{split}.csv"));
        fs::read(&path).with_context(|| path.display().to_string())
    })
}

fn input_bytes(
    test: bool,
    target: &str,
    mut read: impl FnMut(&str) -> Result<Vec<u8>>,
) -> Result<(Value, Labels)> {
    let mut ids = json!({});
    let mut labels = Labels::new();
    for split in ["train", "validation"]
        .into_iter()
        .chain(test.then_some("test"))
    {
        let bytes = read(split)?;
        let y = fixtures::labels(&bytes, target)?;
        ensure!(!y.is_empty() && y.iter().all(|x| x.is_finite()));
        ids[split] = json!({"rows": y.len(), "sha256": crate::install::sha256(&bytes[..])?});
        let sweeps = if target == "scaled_spl_db" {
            let sweeps = noise::Sweeps::read(&bytes, split)?;
            for previous in labels.values().filter_map(|l| l.sweeps.as_ref()) {
                ensure!(previous.disjoint(&sweeps), "shared airfoil settings");
            }
            Some(sweeps)
        } else {
            None
        };
        labels.insert(split.into(), Targets { values: y, sweeps });
    }
    Ok((ids, labels))
}

fn tree_config(classes: usize) -> Value {
    let (objective, metric) = match classes {
        0 => ("reg:squarederror", "rmse"),
        2 => ("binary:logistic", "logloss"),
        _ => ("multi:softprob", "mlogloss"),
    };
    json!({"version":"3.4.1", "booster":"gbtree", "tree_method":"hist", "device":"cpu",
        "nthread":1, "boost_from_average":1, "eta":0.05, "objective":objective,
        "eval_metric":metric, "max_rounds":2000, "patience":50})
}

pub(super) fn width(profile: &Value) -> Result<usize> {
    let mut n = 2 * profile["columns"]
        .as_array()
        .context("missing columns")?
        .len();
    if let Some(fitted) = profile.get("piecewise_edges") {
        for column in fitted.as_array().context("invalid piecewise inputs")? {
            let edges = column["edges"].as_array().context("missing fitted knots")?;
            ensure!((1..=65).contains(&edges.len()), "invalid knot count");
            n += edges.len().saturating_sub(2);
        }
    }
    if let Some(vocab) = profile["vocabularies"].as_array() {
        for v in vocab {
            let w = v["width"].as_u64().context("missing vocabulary width")?;
            n = n
                .checked_add(usize::try_from(w)?)
                .context("invalid width")?;
        }
    }
    ensure!(n > 0);
    Ok(n)
}

struct Run {
    cli: Worker,
    tree: Option<Worker>,
    test: bool,
}

impl Run {
    fn new(library: Option<&Path>, test: bool) -> Result<Self> {
        Ok(Self {
            cli: Worker::rust("TabRivet", crate::build("tabrivet", true)?),
            tree: library.map(Worker::trees).transpose()?,
            test,
        })
    }

    fn workers(&self) -> Result<Value> {
        let mut hashes = json!({"cli":digest(&self.cli.bin)?});
        if let Some(w) = &self.tree {
            hashes["trees"] = json!(digest(&w.bin)?);
            hashes["xgboost"] = json!(digest(w.library.as_deref().context("missing library")?)?);
        }
        Ok(hashes)
    }

    fn predict(
        &self,
        dir: &Path,
        run: &Path,
        labels: &Labels,
    ) -> Result<BTreeMap<String, Vec<f64>>> {
        let mut predictions = BTreeMap::new();
        for (split, y) in labels {
            if split == "train" {
                continue;
            }
            let output = run.join(format!("{split}.csv"));
            let mut cmd = self.cli.command();
            cmd.arg("predict").arg(run.join("best.safetensors"));
            cmd.arg(dir.join(format!("{split}.csv")));
            let reply = invoke(cmd.args(["--threads", "1", "-o"]).arg(&output))?;
            ensure!(reply["rows"] == y.values.len() && reply["threads"] == 1);
            predictions.insert(split.clone(), fixtures::csv_predictions(&output)?);
        }
        Ok(predictions)
    }

    fn dataset(
        &self,
        dir: &Path,
        case: (&str, &str, usize),
        trace: &mut impl Write,
    ) -> Result<Value> {
        let (name, recipe, _) = case;
        let source = Path::new("examples").join(name);
        fs::create_dir(dir)?;
        for file in files(self.test) {
            fs::copy(source.join(file), dir.join(file))
                .with_context(|| format!("{name}/{file}"))?;
        }
        self.prepared(dir, case, &config(name, recipe)?, trace)
    }

    // The same frozen-input comparison can start from a bundled split or
    // a newly constructed fold. The worker sees only these local files.
    fn prepared(
        &self,
        dir: &Path,
        (name, recipe, classes): (&str, &str, usize),
        text: &str,
        trace: &mut impl Write,
    ) -> Result<Value> {
        fs::write(dir.join(recipe), text)?;
        let mut data = json!({"dataset":name, "recipe":recipe, "recipe_sha256":digest(&dir.join(recipe))?,
            "classes":classes, "selection_metric":if classes == 0 {"rmse"} else {"log_loss"}});
        let mut labels = Labels::new();
        let mut fits = vec![];
        for seed in SEEDS {
            println!("{name}/{recipe} · seed {seed}");
            let yaml = dir.join(format!("{seed}.yaml"));
            fs::write(&yaml, seeded_text(text, seed)?)?;
            let run = dir.join(seed.to_string());
            let mut cmd = self.cli.command();
            cmd.arg("train").arg(&yaml).arg("--run").arg(&run);
            let job = timed(cmd.args(["--device", "cpu", "--quiet"]), None, 0)?;
            let report = &job["result"];
            let model = run.join("best.safetensors");
            let latest = run.join("latest.safetensors");
            let mut checkpoint = invoke(self.cli.command().arg("inspect").arg(latest))?;
            let selected = invoke(self.cli.command().arg("inspect").arg(&model))?;
            let profile = checkpoint["profile"].take();
            let mut settings = checkpoint["progress"]["settings"].take();
            ensure!(
                settings["seed"] == seed
                    && settings["threads"] == 1
                    && report["device"] == "cpu"
                    && checkpoint["progress"]["best"] == report["best"]
                    && selected["profile"] == profile
                    && selected["progress"].is_null()
            );
            settings
                .as_object_mut()
                .context("missing settings")?
                .remove("seed");
            let features = width(&profile)?;
            if fits.is_empty() {
                let target = profile["schema"]["target"]
                    .as_str()
                    .context("missing target")?;
                (data["inputs"], labels) = inputs(dir, self.test, target)?;
                data["profile"] = profile;
                data["training"] = settings;
                data["features"] = json!(features);
                if self.tree.is_some() {
                    data["xgboost"] = tree_config(classes);
                }
            } else {
                ensure!(
                    data["profile"] == profile && data["training"] == settings,
                    "seed changed preprocessing or settings"
                );
            }
            for split in ["train", "validation"] {
                ensure!(
                    report["inputs"][split] == data["inputs"][split],
                    "unexpected {split} rows"
                );
            }
            // One frozen, training-fitted design for all seeds, including missingness
            // and categorical channels. Never parse the raw features as floats.
            if fits.is_empty() && self.tree.is_some() {
                for (split, y) in &labels {
                    let csv = dir.join(format!("{split}.csv"));
                    let matrix = matrix_path(dir, split);
                    let hash = fixtures::matrix(
                        &self.cli.bin,
                        &model,
                        &csv,
                        &matrix,
                        features,
                        &y.values,
                    )?;
                    data["matrices"][split] = json!({"sha256":hash,"labels_sha256":digest(&csv.with_extension("labels"))?});
                }
            }
            let mut record = Trace {
                dataset: name.into(),
                variant: variant(recipe).map(String::from),
                seed,
                method: "TabRivet".into(),
                predictions: self.predict(dir, &run, &labels)?,
                review: BTreeMap::new(),
            };
            let mut fit = json!({"seed":seed, "recipe_sha256":digest(&yaml)?,
                "TabRivet":{"epoch":report["best"]["epoch"], "completed_epochs":report["completed_epochs"],
                    "train_wall_seconds":job["wall_seconds"], "fit_peak_rss_bytes":report["peak_rss_bytes"],
                    "content_sha256":selected["content_sha256"], "model_bytes":model.metadata()?.len(),
                    "scores":record.save(trace, &labels, classes)?}});
            if let Some(w) = &self.tree {
                let args = [features.to_string(), classes.to_string(), seed.to_string()];
                let mut job = timed(w.command().arg("fit").arg(dir).args(args), None, 0)?;
                let model = run.join("trees.ubj");
                fs::rename(dir.join("trees.ubj"), &model)?;
                record.method = "XGBoost".into();
                for (split, values) in &mut record.predictions {
                    *values = serde_json::from_value(job["result"][split].take())?;
                }
                fit["XGBoost"] = json!({"rounds":job["result"]["rounds"],
                    "fit_and_export_wall_seconds":job["wall_seconds"],
                    "fit_peak_rss_bytes":job["result"]["fit_peak_rss_bytes"],
                    "model_sha256":digest(&model)?, "model_bytes":model.metadata()?.len(),
                    "scores":record.save(trace, &labels, classes)?});
            }
            fits.push(fit);
        }
        for split in labels.keys() {
            let csv = dir.join(format!("{split}.csv"));
            ensure!(digest(&csv)? == data["inputs"][split]["sha256"]);
            if self.tree.is_some() {
                let m = &data["matrices"][split];
                ensure!(
                    digest(&matrix_path(dir, split))? == m["sha256"]
                        && digest(&csv.with_extension("labels"))? == m["labels_sha256"],
                    "{name}: {split} matrix changed during run"
                );
            }
        }
        data["fits"] = json!(fits);
        Ok(data)
    }
}

fn hash(v: &Value) -> bool {
    v.as_str().is_some_and(valid_hash)
}

/// Rebuild every score from the original labels and archived predictions.
/// The charts can consume the checked predictions as the trace streams by.
pub(super) fn verify(
    dir: &Path,
    suite: Suite,
    mut observe: impl FnMut(Trace) -> Result<()>,
) -> Result<Value> {
    let manifest = dir.join(suite.manifest());
    if dir == Path::new("benchmarks/results") {
        ensure!(
            digest(&manifest)? == suite.audited,
            "published {} study changed",
            suite.name
        );
    }
    let study = read_json(&manifest)?;
    let file = dir.join(suite.trace());
    replay(&study, &file, |archive| {
        let datasets = study["datasets"].as_array().context("missing datasets")?;
        let mut cases = suite.cases.iter().copied();
        ensure!(!datasets.is_empty());
        if suite.validation_grid() {
            ensure!(
                !archive.test && !archive.trees && datasets.len() == suite.cases.len(),
                "expected a validation-only grid"
            );
        }
        if suite.name == noise::PAIRED.name {
            ensure!(
                datasets.len() == suite.cases.len(),
                "incomplete airfoil comparison"
            );
        }
        for data in datasets {
            let case = cases
                .find(|c| data["dataset"] == c.0 && data["recipe"] == c.1)
                .context("unexpected dataset or order")?;
            let base = Path::new("examples").join(case.0);
            let target = data["profile"]["schema"]["target"]
                .as_str()
                .context("missing target")?;
            let expected = inputs(&base, archive.test, target)?;
            archive.dataset(data, case, &config(case.0, case.1)?, expected, &mut observe)?;
        }
        Ok(())
    })?;
    Ok(study)
}

struct Replay<'a> {
    test: bool,
    trees: bool,
    records: &'a mut dyn Iterator<Item = serde_json::Result<Trace>>,
}

fn replay<T>(
    study: &Value,
    file: &Path,
    check: impl FnOnce(&mut Replay<'_>) -> Result<T>,
) -> Result<T> {
    let workers = &study["workers_sha256"];
    let trees = !workers["trees"].is_null();
    let test = study["include_test"]
        .as_bool()
        .context("missing split policy")?;
    ensure!(
        study["version"] == 1
            && study["threads"] == 1
            && study["selection_split"] == "validation"
            && hash(&workers["cli"])
            && if trees {
                hash(&workers["trees"]) && hash(&workers["xgboost"])
            } else {
                workers["xgboost"].is_null()
            }
    );
    ensure!(
        digest(file)? == study["trace_sha256"],
        "prediction trace changed"
    );
    let mut stream = GzDecoder::new(BufReader::new(fs::File::open(file)?));
    let mut records =
        serde_json::Deserializer::from_reader(BufReader::new(&mut stream)).into_iter::<Trace>();
    let result = check(&mut Replay {
        test,
        trees,
        records: &mut records,
    })?;
    ensure!(
        records.next().transpose()?.is_none() && stream.into_inner().fill_buf()?.is_empty(),
        "extra trace data"
    );
    Ok(result)
}

impl Replay<'_> {
    fn dataset(
        &mut self,
        data: &Value,
        (name, recipe, classes): (&str, &str, usize),
        text: &str,
        (ids, labels): (Value, Labels),
        mut observe: impl FnMut(Trace) -> Result<()>,
    ) -> Result<()> {
        let trees = self.trees;
        let schema = &data["profile"]["schema"];
        ensure!(
            data["dataset"] == name
                && data["recipe"] == recipe
                && data["recipe_sha256"] == crate::install::sha256(text.as_bytes())?
                && data["inputs"] == ids
                && data["classes"] == classes
                && data["training"]["threads"] == 1
                && data["features"] == width(&data["profile"])?
                && if classes == 0 {
                    schema["task"] == "regression"
                        && schema["classes"].is_null()
                        && data["selection_metric"] == "rmse"
                } else if classes == 2 {
                    schema["task"] == "binary"
                        && schema["classes"].is_null()
                        && data["selection_metric"] == "log_loss"
                } else {
                    schema["task"] == "multiclass"
                        && schema["classes"] == classes
                        && data["selection_metric"] == "log_loss"
                },
            "invalid {name} inputs or config"
        );
        if trees {
            ensure!(data["xgboost"] == tree_config(classes));
            let matrices = data["matrices"].as_object().context("missing matrices")?;
            ensure!(matrices.len() == labels.len());
            for (split, y) in &labels {
                let m = matrices.get(split).context("missing matrix")?;
                let bytes: Vec<_> = y.values.iter().flat_map(|v| v.to_le_bytes()).collect();
                ensure!(
                    hash(&m["sha256"]) && m["labels_sha256"] == crate::install::sha256(&bytes[..])?
                );
            }
        } else {
            ensure!(data["xgboost"].is_null() && data["matrices"].is_null());
        }
        let fits = data["fits"].as_array().context("missing fits")?;
        ensure!(fits.len() == SEEDS.len());
        for (fit, seed) in fits.iter().zip(SEEDS) {
            ensure!(
                fit["seed"] == seed
                    && fit["recipe_sha256"]
                        == crate::install::sha256(seeded_text(text, seed)?.as_bytes())?
                    && fit["XGBoost"].is_object() == trees
            );
            let net = &fit["TabRivet"];
            let completed = net["completed_epochs"]
                .as_u64()
                .context("missing epoch count")?;
            ensure!(
                net["epoch"]
                    .as_u64()
                    .is_some_and(|n| (1..=completed).contains(&n))
                    && data["training"]["epochs"]
                        .as_u64()
                        .is_some_and(|n| n >= completed)
                    && (!trees
                        || fit["XGBoost"]["rounds"]
                            .as_u64()
                            .is_some_and(|n| (1..=2000).contains(&n)))
            );
            for (method, time) in [("TabRivet", "train_wall_seconds")]
                .into_iter()
                .chain(trees.then_some(("XGBoost", "fit_and_export_wall_seconds")))
            {
                let mut r = self.records.next().context("short prediction trace")??;
                let m = &fit[method];
                ensure!(
                    r.dataset == name
                        && r.variant.as_deref() == variant(recipe)
                        && r.seed == seed
                        && r.method == method
                        && hash(
                            &m[if method == "TabRivet" {
                                "content_sha256"
                            } else {
                                "model_sha256"
                            }]
                        )
                        && m["model_bytes"].as_u64().is_some_and(|n| n > 0)
                        && m[time].as_f64().is_some_and(|t| t > 0.)
                        && (m["fit_peak_rss_bytes"].is_null()
                            || m["fit_peak_rss_bytes"].as_u64().is_some_and(|n| n > 0))
                        && scores_match(&m["scores"], &r.score(&labels, classes)?),
                    "{name} {method} seed {seed}: invalid result"
                );
                observe(r)?;
            }
        }
        Ok(())
    }
}

// libm can round log and sqrt differently across platforms.
fn scores_match(recorded: &Value, computed: &Value) -> bool {
    match (recorded, computed) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && b.iter()
                    .all(|(k, v)| a.get(k).is_some_and(|s| scores_match(s, v)))
        }
        (Value::Number(a), Value::Number(b)) => a
            .as_f64()
            .zip(b.as_f64())
            .is_some_and(|(x, y)| (x - y).abs() < 1e-12 * y.abs().max(1.)),
        _ => false,
    }
}

pub fn run(args: Args, suite: Suite) -> Result<()> {
    let dir = if let Some(dir) = args.archive {
        dir
    } else {
        let cases: Vec<_> = suite
            .cases
            .iter()
            .copied()
            .filter(|c| args.dataset.as_deref().is_none_or(|n| n == c.0))
            .collect();
        ensure!(
            !cases.is_empty(),
            "choose --dataset from {}",
            suite
                .cases
                .iter()
                .map(|c| c.0)
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
                .join(", ")
        );
        for &(name, recipe, _) in &cases {
            config(name, recipe)?;
            for file in files(args.include_test) {
                let path = Path::new("examples").join(name).join(file);
                ensure!(path.is_file(), "missing {}", path.display());
            }
        }
        let run = Run::new(args.xgboost.as_deref(), args.include_test)?;
        let workers = run.workers()?;
        let dir = crate::output_dir(&format!("{}.", suite.name))?;
        println!("Saving runs in {}", dir.display());
        let file = dir.join(suite.trace());
        let mut trace = GzEncoder::new(
            BufWriter::new(fs::File::create_new(&file)?),
            Compression::fast(),
        );
        let mut datasets = vec![];
        for case in cases {
            let folder = if suite.validation_grid() || suite.name == noise::PAIRED.name {
                dir.join(format!("{}-{}", case.0, case.1.trim_end_matches(".yaml")))
            } else {
                dir.join(case.0)
            };
            datasets.push(run.dataset(&folder, case, &mut trace)?);
        }
        trace.finish()?.flush()?;
        ensure!(workers == run.workers()?, "worker changed during run");
        save(
            &dir.join(suite.manifest()),
            &json!({"version":1, "workers_sha256":workers, "threads":1,
            "include_test":run.test, "selection_split":"validation", "trace_sha256":digest(&file)?,
            "datasets":datasets}),
        )?;
        dir
    };
    let mut queues = Vec::new();
    let study = verify(&dir, suite, |trace| {
        if suite.name == REVIEW.name {
            queues.push(trace.review);
        }
        Ok(())
    })?;
    if suite.name == grid::GRID.name {
        grid::print(&study)?;
        println!("Verified {}", dir.join(suite.manifest()).display());
        return Ok(());
    }
    if suite.name == noise::GRID.name || suite.name == noise::PAIRED.name {
        noise::print(&study, suite.validation_grid())?;
        println!("Verified {}", dir.join(suite.manifest()).display());
        return Ok(());
    }
    let mut queues = queues.into_iter();
    for d in study["datasets"].as_array().context("missing datasets")? {
        println!(
            "\n{} · {} fitted channels · {}",
            d["dataset"].as_str().context("missing dataset")?,
            d["features"],
            if d["classes"] == 0 {
                "RMSE (Wh) ↓"
            } else {
                "Log loss ↓"
            }
        );
        for split in ["train", "validation", "test"] {
            if let Some(n) = d["inputs"][split]["rows"].as_u64() {
                println!("  {split} · {n} rows");
            }
        }
        for fit in d["fits"].as_array().context("missing fits")? {
            for method in ["TabRivet", "XGBoost"] {
                if fit[method].is_null() {
                    continue;
                }
                let field = d["selection_metric"].as_str().context("missing metric")?;
                let scores = &fit[method]["scores"];
                print!(
                    "  {method} · seed {} · validation {:.6}",
                    fit["seed"],
                    scores["validation"][field]
                        .as_f64()
                        .context("missing validation")?
                );
                if let Some(score) = scores["test"][field].as_f64() {
                    print!(" · test {score:.6}");
                }
                for split in ["validation", "test"] {
                    if let Some(ap) = scores[split]["average_precision"].as_f64() {
                        print!(" · {split} AP ↑ {ap:.5}");
                    }
                }
                let (key, scope) = if method == "TabRivet" {
                    ("train_wall_seconds", "train")
                } else {
                    ("fit_and_export_wall_seconds", "fit + export")
                };
                println!(
                    " · {scope} {:.3} s · {} peak RAM at fit",
                    fit[method][key].as_f64().context("missing wall time")?,
                    crate::ram_mib(&fit[method]["fit_peak_rss_bytes"])
                );
                if let Some(split_queues) = queues.next() {
                    for split in ["validation", "test"] {
                        if let Some(review) = split_queues.get(split) {
                            let b = &review.budgets[9];
                            println!(
                                "    {split} · {} positives in {} rows · review top 10% ({} rows) · expected hits ↑ {:.2} ({}–{})",
                                review.positives, review.rows, b.reviewed, b.mean, b.min, b.max
                            );
                        }
                    }
                }
            }
        }
    }
    println!("Verified {}", dir.join(suite.manifest()).display());
    Ok(())
}
