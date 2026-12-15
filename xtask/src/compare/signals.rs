//! Paired quality runs. Only validation selects checkpoints; replay needs
//! the example files and prediction trace, not either training executable.
use super::{Worker, digest, fixtures, invoke, read_json, save, seeded_recipe, valid_hash};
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

const FILE: &str = "native-signals.json";
const TRACE: &str = "signals.jsonl.gz";
const AUDITED: &str = "54ed399720feb876b8386af32bc18c43e3204210afdeae904be77f7e6353419e";
const SEEDS: [u64; 3] = [42, 7, 123];
const CASES: [(&str, &str, usize); 2] = [
    ("energy", "forecast.yaml", 0),
    ("motion", "classifier.yaml", 6),
];

#[derive(clap::Args)]
pub struct Args {
    /// Official XGBoost 3.4.1 library. Omit for TabRivet alone.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Score the held-out rows with the validation-selected models.
    #[arg(long)]
    include_test: bool,
    #[arg(long, value_parser = ["energy", "motion"])]
    dataset: Option<String>,
    /// Replay saved predictions instead of fitting (default: benchmarks/results).
    #[arg(long, num_args = 0..=1, default_missing_value = "benchmarks/results", conflicts_with_all = ["dataset", "include_test", "xgboost"])]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Trace {
    pub dataset: String,
    pub seed: u64,
    pub method: String,
    pub predictions: BTreeMap<String, Vec<f64>>,
}

type Labels = BTreeMap<String, Vec<f32>>;

fn files(recipe: &str, test: bool) -> impl Iterator<Item = &str> {
    [recipe, "train.csv", "validation.csv"]
        .into_iter()
        .chain(test.then_some("test.csv"))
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
    fn score(&self, labels: &Labels, classes: usize) -> Result<Value> {
        ensure!(self.predictions.len() + 1 == labels.len());
        let mut scores = json!({});
        for (split, y) in labels {
            if split != "train" {
                let p = self.predictions.get(split).context("missing predictions")?;
                scores[split] = fixtures::score(y, p, classes)?;
            }
        }
        Ok(scores)
    }

    fn save(&self, trace: &mut impl Write, labels: &Labels, classes: usize) -> Result<Value> {
        let scores = self.score(labels, classes)?;
        serde_json::to_writer(&mut *trace, self)?;
        trace.write_all(b"\n")?;
        Ok(scores)
    }
}

fn inputs(base: &Path, test: bool, target: &str) -> Result<(Value, Labels)> {
    let mut ids = json!({});
    let mut labels = Labels::new();
    for split in ["train", "validation"]
        .into_iter()
        .chain(test.then_some("test"))
    {
        let path = base.join(format!("{split}.csv"));
        let bytes = fs::read(&path).with_context(|| path.display().to_string())?;
        let y = fixtures::labels(&bytes, target)?;
        ensure!(!y.is_empty() && y.iter().all(|x| x.is_finite()));
        ids[split] = json!({"rows": y.len(), "sha256": crate::install::sha256(&bytes[..])?});
        labels.insert(split.into(), y);
    }
    Ok((ids, labels))
}

fn tree_config(classes: usize) -> Value {
    let (objective, metric) = if classes == 0 {
        ("reg:squarederror", "rmse")
    } else {
        ("multi:softprob", "mlogloss")
    };
    json!({"version":"3.4.1", "booster":"gbtree", "tree_method":"hist", "device":"cpu",
        "nthread":1, "boost_from_average":1, "eta":0.05, "objective":objective,
        "eval_metric":metric, "max_rounds":2000, "patience":50})
}

fn width(profile: &Value) -> Result<usize> {
    let mut n = 2 * profile["columns"]
        .as_array()
        .context("missing columns")?
        .len();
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
            ensure!(reply["rows"] == y.len() && reply["threads"] == 1);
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
        let (name, recipe, classes) = case;
        let source = Path::new("examples").join(name);
        fs::create_dir(dir)?;
        for file in files(recipe, self.test) {
            fs::copy(source.join(file), dir.join(file))
                .with_context(|| format!("{name}/{file}"))?;
        }
        let mut data = json!({"dataset":name, "recipe":recipe, "recipe_sha256":digest(&dir.join(recipe))?,
            "classes":classes, "selection_metric":if classes == 0 {"rmse"} else {"log_loss"}});
        let mut labels = Labels::new();
        let mut fits = vec![];
        for seed in SEEDS {
            println!("{name} · seed {seed}");
            let yaml = dir.join(format!("{seed}.yaml"));
            fs::write(&yaml, seeded_recipe(&dir.join(recipe), seed)?)?;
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
                    let hash = fixtures::matrix(&self.cli.bin, &model, &csv, &matrix, features, y)?;
                    data["matrices"][split] = json!({"sha256":hash,"labels_sha256":digest(&csv.with_extension("labels"))?});
                }
            }
            let mut record = Trace {
                dataset: name.into(),
                seed,
                method: "TabRivet".into(),
                predictions: self.predict(dir, &run, &labels)?,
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
pub(super) fn verify(dir: &Path, mut observe: impl FnMut(&Trace) -> Result<()>) -> Result<Value> {
    let manifest = dir.join(FILE);
    if dir == Path::new("benchmarks/results") {
        ensure!(
            digest(&manifest)? == AUDITED,
            "published signal study changed"
        );
    }
    let study = read_json(&manifest)?;
    let file = dir.join(TRACE);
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
        digest(&file)? == study["trace_sha256"],
        "prediction trace changed"
    );
    let mut stream = GzDecoder::new(BufReader::new(fs::File::open(file)?));
    let mut records =
        serde_json::Deserializer::from_reader(BufReader::new(&mut stream)).into_iter::<Trace>();
    let datasets = study["datasets"].as_array().context("missing datasets")?;
    let mut cases = CASES.into_iter();
    ensure!(!datasets.is_empty());
    for data in datasets {
        let (name, recipe, classes) = cases
            .find(|c| data["dataset"] == c.0)
            .context("unexpected dataset or order")?;
        let base = Path::new("examples").join(name);
        let path = base.join(recipe);
        let schema = &data["profile"]["schema"];
        let target = schema["target"].as_str().context("missing target")?;
        let (ids, labels) = inputs(&base, test, target)?;
        ensure!(
            data["recipe"] == recipe
                && data["recipe_sha256"] == digest(&path)?
                && data["inputs"] == ids
                && data["classes"] == classes
                && data["training"]["threads"] == 1
                && data["features"] == width(&data["profile"])?
                && if classes == 0 {
                    schema["task"] == "regression"
                        && schema["classes"].is_null()
                        && data["selection_metric"] == "rmse"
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
                let bytes: Vec<_> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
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
                        == crate::install::sha256(seeded_recipe(&path, seed)?.as_bytes())?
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
                let r = records.next().context("short prediction trace")??;
                let m = &fit[method];
                ensure!(
                    r.dataset == name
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
                observe(&r)?;
            }
        }
    }
    ensure!(
        records.next().transpose()?.is_none() && stream.into_inner().fill_buf()?.is_empty(),
        "extra trace data"
    );
    Ok(study)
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

pub fn run(args: Args) -> Result<()> {
    let dir = if let Some(dir) = args.archive {
        dir
    } else {
        let cases: Vec<_> = CASES
            .into_iter()
            .filter(|c| args.dataset.as_deref().is_none_or(|n| n == c.0))
            .collect();
        for &(name, recipe, _) in &cases {
            for file in files(recipe, args.include_test) {
                let path = Path::new("examples").join(name).join(file);
                ensure!(path.is_file(), "missing {}", path.display());
            }
        }
        let run = Run {
            cli: Worker::rust("TabRivet", crate::build("tabrivet", true)?),
            tree: args.xgboost.as_deref().map(Worker::trees).transpose()?,
            test: args.include_test,
        };
        let workers = run.workers()?;
        let dir = crate::output_dir("signals.")?;
        println!("Saving runs in {}", dir.display());
        let file = dir.join(TRACE);
        let mut trace = GzEncoder::new(
            BufWriter::new(fs::File::create_new(&file)?),
            Compression::fast(),
        );
        let mut datasets = vec![];
        for case in cases {
            datasets.push(run.dataset(&dir.join(case.0), case, &mut trace)?);
        }
        trace.finish()?.flush()?;
        ensure!(workers == run.workers()?, "worker changed during run");
        save(
            &dir.join(FILE),
            &json!({"version":1, "workers_sha256":workers, "threads":1,
            "include_test":run.test, "selection_split":"validation", "trace_sha256":digest(&file)?,
            "datasets":datasets}),
        )?;
        dir
    };
    let study = verify(&dir, |_| Ok(()))?;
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
            }
        }
    }
    println!("Verified {}", dir.join(FILE).display());
    Ok(())
}
