//! Create verified training and validation artifacts for every task before
//! preparing any held-out input. The same lock is checked again on replay.
use super::{
    super::{Run, fixtures, invoke, matrix_path, save, seeded_text},
    Case, DATASETS, Dataset, Engine, Experiment, Export, FILE, Fit, PROTOCOL, Plan, Study, TRACE,
    design, digest, exports, inputs, lock, protocol, quality, scoring_splits, service, sha256,
};
use crate::compare::atlas::{Timing, worker};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

impl Case {
    fn recipe(self, dir: &Path) -> PathBuf {
        if self.shared {
            dir.join("shared.yaml")
        } else {
            dir.join(format!("{}.yaml", self.seed))
        }
    }

    fn yaml(self) -> Result<String> {
        let text = seeded_text(&fs::read_to_string(self.dataset.recipe())?, self.seed)?;
        if self.shared {
            ensure!(
                text.matches("model: {").count() == 1,
                "unexpected model recipe"
            );
            Ok(text.replace("model: {", "model: {shared_members: 3, "))
        } else {
            Ok(text)
        }
    }

    fn profile(self, base: &Value) -> Value {
        let mut profile = base.clone();
        if self.shared {
            profile["model"]["shared_members"] = json!(3);
        }
        profile
    }
}

fn training_inputs(ex: &Experiment) -> Value {
    let mut ids = json!({});
    for split in ["train", "validation"] {
        let info = &ex.design.splits[split];
        ids[split] = json!({"rows":info.rows,"sha256":info.csv_sha256});
    }
    ids
}

pub(super) fn native(run: &Run, root: &Path, ex: &Experiment, case: Case) -> Result<Fit> {
    native_inputs(run, root, case, &ex.design.profile, &training_inputs(ex))
}

// Calibration selects epochs on only part of the original validation file.
// Both protocols check the independently fitted training profile and exact IDs.
pub(super) fn native_inputs(
    run: &Run,
    root: &Path,
    case: Case,
    base: &Value,
    inputs: &Value,
) -> Result<Fit> {
    let path = case.recipe(&root.join(case.dataset.key()));
    fs::write(&path, case.yaml()?)?;
    let check = invoke(run.cli.command().arg("check").arg(&path))?;
    ensure!(
        check["profile"] == case.profile(base) && check["inputs"] == *inputs,
        "different {case:?} training profile or inputs"
    );
    Fit::native(run, root, case, &path, &check)
}

fn matrix(run: &Run, root: &Path, ex: &Experiment, split: &str) -> Result<()> {
    let d = ex.dataset;
    let dir = root.join(d.key());
    let source = dir.join(format!("{split}.csv"));
    let info = &ex.design.splits[split];
    let labels = fixtures::labels(&fs::read(&source)?, d.target())?;
    let first = ex.fits.first().context("missing first fit")?.case;
    ensure!(first.engine == Engine::TabRivet && first.seed == super::SEEDS[0]);
    let fitted = first.model(root);
    ensure!(digest(&source)? == info.csv_sha256 && labels.len() == info.rows);
    let id = fixtures::matrix(
        &run.cli.bin,
        &fitted,
        &source,
        &matrix_path(&dir, split),
        d.channels(),
        &labels,
    )?;
    ensure!(
        id == info.matrix_sha256 && digest(&source.with_extension("labels"))? == info.labels_sha256,
        "fitted matrix differs: {d:?} {split}"
    );
    Ok(())
}

pub(super) fn record(path: &Path, process: Timing) -> Result<Export> {
    process.check()?;
    let bytes = fs::read(path)?;
    Ok(Export {
        process,
        csv_sha256: sha256(bytes.as_slice())?,
        csv_bytes: bytes.len(),
    })
}

fn export(run: &Run, root: &Path, ex: &mut Experiment, split: &'static str) -> Result<()> {
    let d = ex.dataset;
    let dir = root.join(d.key());
    let raw = dir.join(format!("{split}.csv"));
    let encoded = matrix_path(&dir, split);
    let rows = ex.design.splits[split].rows;
    for f in &mut ex.fits {
        let input = match f.case.engine {
            Engine::TabRivet => &raw,
            Engine::XGBoost => &encoded,
        };
        let out = f.case.folder(root).join(format!("{split}.csv"));
        let process = f.predict(run, root, input, &out, rows)?;
        f.exports.insert(split.to_owned(), record(&out, process)?);
    }
    let out = d.mean_path(root, split);
    let (process, result) = worker(&service::command(
        &run.cli, root, ex, "resident", &raw, &out,
    )?)?;
    service::check_worker(ex, "resident", &result, rows)?;
    ex.means.insert(split.to_owned(), record(&out, process)?);
    let test = split == "test";
    let (_, labels) = inputs(&d.source(), test, d.target())?;
    let mut data = BTreeMap::new();
    for name in scoring_splits(test) {
        for (path, e) in ex.exports(root, name) {
            let csv = fs::read(path)?;
            ensure!(sha256(csv.as_slice())? == e.csv_sha256);
            data.insert(e.csv_sha256.as_str(), csv);
        }
    }
    let (_, choice) = quality::analyze(ex, &data, &labels, run.tree.is_some(), test)?;
    if test {
        ensure!(
            choice == ex.selected_mean,
            "validation choice changed during test export"
        );
    } else {
        ex.selected_mean = choice;
    }
    Ok(())
}

pub(super) fn validation(run: &Run, root: &Path, d: Dataset) -> Result<Experiment> {
    let dir = root.join(d.key());
    fs::create_dir(&dir)?;
    let mut ex = Experiment {
        dataset: d,
        design: design::build(d, false)?,
        fits: vec![],
        means: BTreeMap::new(),
        selected_mean: super::Choices::default(),
        serving: vec![],
    };
    for file in ["train.csv", "validation.csv"] {
        fs::copy(d.source().join(file), dir.join(file))?;
    }
    let trees = run.tree.is_some();
    // Prepare the matched matrices from the first native model, then
    // interleave each tree fit with the native fit at the same seed.
    for case in d.schedule(trees) {
        let fit = match case.engine {
            Engine::TabRivet => native(run, root, &ex, case)?,
            Engine::XGBoost => Fit::trees(run, root, case, &dir)?,
        };
        fit.check_selection(Some(root))?;
        println!(
            "{d:?} · {:?} seed {} · selected {}",
            case.engine, case.seed, fit.selected
        );
        ex.fits.push(fit);
        if ex.fits.len() == 1 {
            for split in ["train", "validation"] {
                matrix(run, root, &ex, split)?;
            }
        }
    }
    export(run, root, &mut ex, "validation")?;
    ex.check(trees, false, Some(root))?;
    println!("{d:?} · validation selected mean: {:?}", ex.selected_mean);
    Ok(ex)
}

pub(super) fn check_files(root: &Path, ex: &Experiment) -> Result<()> {
    let d = ex.dataset;
    let dir = root.join(d.key());
    for (split, info) in &ex.design.splits {
        ensure!(
            digest(&dir.join(format!("{split}.csv")))? == info.csv_sha256
                && digest(&matrix_path(&dir, split))? == info.matrix_sha256
                && digest(&dir.join(format!("{split}.labels")))? == info.labels_sha256,
            "changed {d:?} {split} files"
        );
    }
    for f in ex.members(Engine::TabRivet)? {
        check_fit(root, ex, f)?;
    }
    Ok(())
}

pub(super) fn check_fit(root: &Path, ex: &Experiment, f: &Fit) -> Result<()> {
    check_inputs(root, f, &ex.design.profile, &training_inputs(ex))
}

pub(super) fn check_inputs(root: &Path, f: &Fit, base: &Value, inputs: &Value) -> Result<()> {
    let d = f.case.dataset;
    let dir = root.join(d.key());
    let c = f.case;
    let fit = c.folder(root);
    let mut config: Value = toml::from_str(&fs::read_to_string(fit.join("config.toml"))?)?;
    // TOML omits absent class counts; the profile spells them as null.
    config["schema"]
        .as_object_mut()
        .context("missing resolved schema")?
        .entry("classes")
        .or_insert(Value::Null);
    let log = fs::read_to_string(fit.join("metrics.jsonl"))?;
    let mut events = log.lines();
    let start: Value = serde_json::from_str(events.next().context("missing start")?)?;
    let stop: Value = serde_json::from_str(events.next_back().context("missing stop")?)?;
    let rows = inputs["train"]["rows"].as_u64().context("training rows")?;
    let updates = rows.div_ceil(c.settings()["batch_size"].as_u64().context("batch")?);
    let n = inputs["validation"]["rows"]
        .as_u64()
        .context("selection rows")?;
    let epochs = f.validation_loss.len() as u64;
    let patience = c.settings()["patience"].as_u64().context("patience")?;
    let status = if epochs == f.selected as u64 + patience {
        "early_stopped"
    } else {
        "completed"
    };
    ensure!(
        config["version"] == 1
            && config["training"] == f.settings
            && config["schema"] == base["schema"]
            && config["model"] == c.profile(base)["model"]
            && start["inputs"] == *inputs
            && start["event"] == "start"
            && start["seed"] == c.seed
            && start["device"] == "cpu"
            && start["warm_start"] == false
            && stop["event"] == "stop"
            && stop["status"] == status
            && stop["rows_in_epoch"] == 0
            && stop["epoch"] == epochs
            && stop["rows_processed"] == rows * epochs
            && stop["updates"] == updates * epochs
            && stop["elapsed_seconds"]
                .as_f64()
                .is_some_and(|s| s > 0. && s <= f.process.wall_seconds),
        "inconsistent {d:?} seed {} run log or configuration",
        c.seed
    );
    ensure!(
        fs::read_to_string(c.recipe(&dir))? == c.yaml()?
            && Fit::epoch_losses(c, events, updates, n)? == f.validation_loss,
        "changed configuration or history"
    );
    Ok(())
}

pub(super) fn held_out(run: &Run, root: &Path, ex: &mut Experiment) -> Result<()> {
    let d = ex.dataset;
    let mut full = design::build(d, true)?;
    let held = full.splits.remove("test").context("missing test")?;
    ensure!(full == ex.design, "training inputs changed");
    ex.design.splits.insert("test".to_owned(), held);
    fs::copy(
        d.source().join("test.csv"),
        root.join(d.key()).join("test.csv"),
    )?;
    matrix(run, root, ex, "test")?;
    export(run, root, ex, "test")
}

// Resident and streamed exports intentionally match. A separate local
// record binds the process costs to their original jobs even if the
// summary is reassembled with the wrong rows. Published runs instead
// pin the entire manifest by SHA-256.
pub(super) fn processes(experiments: &[Experiment]) -> Value {
    Value::Array(
        experiments
            .iter()
            .map(|ex| {
                let fits: Vec<_> = ex
                    .fits
                    .iter()
                    .map(|f| json!({"case":f.case, "process":f.process, "exports":f.exports}))
                    .collect();
                json!({"dataset":ex.dataset, "fits":fits, "means":ex.means, "serving":ex.serving})
            })
            .collect(),
    )
}

pub(super) fn run(library: Option<&Path>, test: bool) -> Result<PathBuf> {
    protocol()?;
    let run = Run::new(library, test)?;
    let workers = run.workers()?;
    let root = crate::output_dir("ensemble.")?;
    println!("Saving ensemble comparison in {}", root.display());
    let mut experiments = Vec::new();
    for d in DATASETS {
        experiments.push(validation(&run, &root, d).with_context(|| format!("validating {d:?}"))?);
    }
    let frozen = lock(&experiments, &workers);
    let path = root.join("selected.json");
    save(&path, &frozen)?;
    let selection_sha256 = digest(&path)?;
    println!("Locked all validation choices at {selection_sha256}");
    for ex in &mut experiments {
        ex.serving = service::collect(&run.cli, &root, ex)?;
        println!(
            "{:?} · {} fresh prediction processes",
            ex.dataset,
            ex.serving.len()
        );
    }
    if test {
        for ex in &mut experiments {
            held_out(&run, &root, ex)?;
        }
    }
    ensure!(
        run.workers()? == workers
            && frozen == lock(&experiments, &workers)
            && selection_sha256 == digest(&path)?,
        "worker or selection changed"
    );
    save(&root.join("processes.json"), &processes(&experiments))?;
    let dir = &root;
    let files = experiments.iter().flat_map(|ex| {
        scoring_splits(test).flat_map(move |split| {
            ex.exports(dir, split)
                .map(|(path, e)| (path, e.csv_sha256.as_str()))
        })
    });
    let trace_sha256 = exports::write(&root.join(TRACE), files)?;
    let study = Study {
        protocol_sha256: PROTOCOL.into(),
        include_test: test,
        workers_sha256: workers,
        selection_sha256,
        trace_sha256,
        experiments,
    };
    save(&root.join(FILE), &serde_json::to_value(study)?)?;
    Ok(root)
}
