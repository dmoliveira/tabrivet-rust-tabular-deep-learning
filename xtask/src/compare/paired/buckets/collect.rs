//! Fit from raw or independently preprocessed CSV. All seeds must see
//! the expected profile. Only then export a shared matrix per design.
use super::{
    super::{Run, Worker, invoke, save},
    Case, Design, Engine, Export, FILE, Fit, PROTOCOL, Plan, Study, cases, check_files, digest,
    matrix_path, serve, trace,
};
use crate::compare::atlas::worker;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct Experiment {
    run: Run,
    rows: Worker,
    inputs: Worker,
    native: Worker,
    previous: Option<Worker>,
    root: PathBuf,
    design: Design,
}

pub(super) fn controls(previous: bool) -> Value {
    json!({"exact_rejected_min_frequency":[1,3], "legacy_exact_profiles":if previous {3} else {0},
        "matching_dense_and_csr":true, "matching_manual_matrices":true})
}

impl Experiment {
    fn workers(&self) -> Result<Value> {
        let mut identities = self.run.workers()?;
        for (key, w) in [
            ("repurchases", &self.rows),
            ("inputs", &self.inputs),
            ("response", &self.native),
        ] {
            identities[key] = json!(digest(&w.bin)?);
        }
        if let Some(old) = &self.previous {
            identities["previous"] = json!(digest(&old.bin)?);
        }
        Ok(identities)
    }

    fn make_csv(&self, test: bool) -> Result<()> {
        let dir = Case::native(0, 42).inputs(&self.root, test);
        let mut cmd = self.rows.command();
        cmd.arg(&dir);
        if test {
            cmd.arg("--include-test");
        }
        let report = invoke(&mut cmd)?;
        ensure!(
            report["test"].is_null() != test
                && self.design.info["recipe_sha256"] == digest(&dir.join("repurchase.yaml"))?
        );
        for (&split, y) in &self.design.labels {
            ensure!(
                report[split] == y.len()
                    && *self.design.csv(Case::native(0, 42), split)
                        == digest(&dir.join(format!("{split}.csv")))?,
                "unexpected {split} rows"
            );
        }
        Ok(())
    }

    fn reject_exact(&self) -> Result<()> {
        let case = Case {
            manual: true,
            ..Case::native(256, 42)
        };
        let raw = Case::native(0, 42).inputs(&self.root, false);
        for min in [1, 3] {
            let path = raw.join(format!("exact-{min}.yaml"));
            let recipe = self
                .design
                .yaml(case)?
                .replace("min_frequency: 1", &format!("min_frequency: {min}"));
            fs::write(&path, recipe)?;
            for cli in std::iter::once(&self.run.cli).chain(&self.previous) {
                let reply = cli.command().arg("check").arg(&path).output()?;
                ensure!(
                    !reply.status.success()
                        && String::from_utf8_lossy(&reply.stderr)
                            .contains("training vocabulary exceeds 4096 levels or 256 KiB"),
                    "expected the exact vocabulary limit at min_frequency {min}"
                );
            }
        }
        Ok(())
    }

    fn prepare(&self, study: &mut Study, case: Case, test: bool) -> Result<()> {
        let dir = case.inputs(&self.root, test);
        let source = Case::native(0, 42).inputs(&self.root, test);
        let mut cmd = self.inputs.command();
        cmd.arg("manual")
            .arg(source)
            .arg(&dir)
            .arg(case.buckets.to_string());
        if test {
            cmd.arg("--test-only");
        }
        let (timing, report) = worker(&cmd)?;
        let mut rows = 0;
        for (&split, y) in &self.design.labels {
            if (split == "test") == test {
                ensure!(
                    *self.design.csv(case, split) == digest(&dir.join(format!("{split}.csv")))?,
                    "manual preprocessor changed {split}"
                );
                rows += y.len();
            }
        }
        ensure!(report["rows"] == rows && report["buckets"] == case.buckets);
        let key = if test {
            format!("{}-test", case.design())
        } else {
            case.name()
        };
        ensure!(study.preparation.insert(key, timing).is_none());
        Ok(())
    }

    fn native_fit(&self, case: Case) -> Result<Fit> {
        let yaml = case.recipe(&self.root);
        fs::write(&yaml, self.design.yaml(case)?)?;
        let check = invoke(self.run.cli.command().arg("check").arg(&yaml))?;
        ensure!(
            check["profile"] == self.design.profile(case) && check.get("row_weights").is_none(),
            "unexpected fitted profile for {case:?}"
        );
        for split in ["train", "validation"] {
            ensure!(
                check["inputs"][split]["rows"] == self.design.labels[split].len()
                    && &check["inputs"][split]["sha256"] == self.design.csv(case, split)
            );
        }
        if case.seed == 42
            && (case.manual || case.buckets == 0)
            && let Some(old) = &self.previous
        {
            let control = invoke(old.command().arg("check").arg(&yaml))?;
            for key in ["profile", "inputs", "buffers"] {
                ensure!(check[key] == control[key], "legacy {key} changed");
            }
        }
        Fit::native(&self.run, &self.root, case, &yaml, &check)
    }

    fn matrix(&self, fit: &Fit, split: &str) -> Result<()> {
        let case = fit.case;
        let dir = case.matrices(&self.root);
        let input = case
            .inputs(&self.root, split == "test")
            .join(format!("{split}.csv"));
        let mut cmd = self.inputs.command();
        cmd.arg("matrix").arg(case.model(&self.root)).arg(input);
        if !case.manual {
            if split == "train" {
                fs::create_dir(&dir)?;
            }
            cmd.arg("--features")
                .arg(matrix_path(&dir, split))
                .arg("--labels")
                .arg(dir.join(format!("{split}.labels")));
        }
        let m = invoke(&mut cmd)?;
        ensure!(
            m["rows"] == self.design.labels[split].len()
                && m["columns"] == case.features()
                && m["content_sha256"].as_str() == fit.content_sha256.as_deref()
                && &m["sha256"] == self.design.matrix(case, split)
                && m["labels_sha256"] == self.design.info["splits"][split]["labels_f32le_sha256"],
            "independent matrix mismatch: {case:?} {split}"
        );
        Ok(())
    }

    fn export(&self, fit: &mut Fit, split: &str) -> Result<()> {
        let case = fit.case;
        let input = match case.engine {
            Engine::TabRivet => case
                .inputs(&self.root, split == "test")
                .join(format!("{split}.csv")),
            Engine::XGBoost => matrix_path(&case.matrices(&self.root), split),
        };
        let path = case.folder(&self.root).join(format!("{split}.csv"));
        let y = &self.design.labels[split];
        let process = fit.predict(&self.run, &self.root, &input, &path, y.len())?;
        let bytes = fs::read(&path)?;
        let score = trace::read(y, &bytes)?;
        if split == "validation" {
            fit.check_loss(score.log_loss)?;
        }
        let export = Export {
            process,
            csv_bytes: bytes.len(),
            csv_sha256: super::sha(&bytes),
            score,
        };
        ensure!(fit.exports.insert(split.to_owned(), export).is_none());
        Ok(())
    }
}

pub(super) fn run(library: Option<&Path>, previous: Option<&Path>, test: bool) -> Result<PathBuf> {
    ensure!(digest(Path::new("benchmarks/hash-buckets-protocol.md"))? == PROTOCOL);
    let mut ex = Experiment {
        run: Run::new(library, test)?,
        rows: Worker::rust("Retail", crate::build("repurchases", true)?),
        inputs: Worker::rust("Inputs", crate::build("hash_inputs", true)?),
        native: Worker::rust("TabRivet", crate::build("response", true)?),
        previous: previous
            .map(Path::canonicalize)
            .transpose()?
            .map(|p| Worker::rust("Previous", p)),
        root: crate::output_dir("hash-buckets.")?,
        design: Design::new(false)?,
    };
    let root = &ex.root;
    println!("Saving repeat-purchase comparison in {}", root.display());
    let mut study = Study {
        version: 1,
        protocol_sha256: PROTOCOL.into(),
        workers_sha256: ex.workers()?,
        design: ex.design.info.clone(),
        include_test: test,
        controls: controls(previous.is_some()),
        preparation: BTreeMap::new(),
        fits: Vec::new(),
        choices: BTreeMap::new(),
        selection_sha256: String::new(),
        trace_sha256: String::new(),
        calls_sha256: String::new(),
    };
    ex.make_csv(false)?;
    ex.reject_exact()?;
    for case in cases(library.is_some()) {
        println!("Fitting {}", case.name());
        if case.manual {
            ex.prepare(&mut study, case, false)?;
        }
        let fit = match case.engine {
            Engine::TabRivet => ex.native_fit(case)?,
            Engine::XGBoost => Fit::trees(&ex.run, root, case, &case.matrices(root))?,
        };
        fit.check_selection(Some(root))?;
        if case.engine == Engine::TabRivet && case.seed == 42 {
            for split in ["train", "validation"] {
                ex.matrix(&fit, split)?;
            }
        }
        study.fits.push(fit);
    }
    for fit in &mut study.fits {
        ex.export(fit, "validation")?;
    }
    study.check_controls(false)?;
    check_files(root, &ex.design, &study.fits)?;
    study.choices = study.choose()?;
    let lock = root.join("selected.json");
    save(&lock, &study.selection())?;
    study.selection_sha256 = digest(&lock)?;
    println!("Locked {:?} at {}", study.choices, study.selection_sha256);
    study.calls_sha256 = serve::run(root, &study, &ex.native, ex.run.tree.as_ref())?;
    if test {
        ex.design = Design::new(true)?;
        study.design = ex.design.info.clone();
        ex.make_csv(true)?;
        for n in [256, 1024] {
            ex.prepare(
                &mut study,
                Case {
                    manual: true,
                    ..Case::native(n, 42)
                },
                true,
            )?;
        }
        for fit in &mut study.fits {
            if fit.case.engine == Engine::TabRivet && fit.case.seed == 42 {
                ex.matrix(fit, "test")?;
            }
            ex.export(fit, "test")?;
        }
        study.check_controls(true)?;
    }
    ensure!(
        study.workers_sha256 == ex.workers()?,
        "worker changed during study"
    );
    study.trace_sha256 = trace::write(root, &study)?;
    save(&root.join(FILE), &serde_json::to_value(&study)?)?;
    Ok(ex.root)
}
