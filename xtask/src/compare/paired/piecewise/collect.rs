//! Generate and check the fitted matrices outside every timed worker.
//! No test file is prepared until all datasets share one validation lock.
use super::{
    super::{Run, Worker, fixtures, inputs, invoke, save},
    CALLS, Case, DATASETS, DESIGNS, Dataset, Design, Engine, Experiment, FILE, Fit, PROTOCOL, Plan,
    Study, design, digest, matrix_path, protocol, requests, selection, serve, spill, trace,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct Workers {
    run: Run,
    response: Worker,
}

impl Workers {
    fn identities(&self) -> Result<Value> {
        let mut hashes = self.run.workers()?;
        hashes["response"] = json!(digest(&self.response.bin)?);
        Ok(hashes)
    }

    fn native(&self, root: &Path, case: Case, design: &Design) -> Result<Fit> {
        let path = case.recipe(root);
        fs::write(&path, case.config(design)?)?;
        let check = invoke(self.run.cli.command().arg("check").arg(&path))?;
        ensure!(
            check["profile"] == design.profile
                && check["buffers"] == design.buffers
                && check["piecewise_spill_bytes"] == json!(design.piecewise_spill_bytes),
            "unexpected preprocessing: {case:?}"
        );
        if let Some(bins) = case.encoding.bins() {
            let n = case.dataset.features().len();
            ensure!(
                check["piecewise_layout"]
                    == json!({
                        "inputs":design.inputs, "parameters":design.parameters,
                        "columns":[{"name":case.dataset.features()[n-1], "requested":bins,
                            "start":n-1, "width":bins, "missing":2*n+bins-2}]
                    }),
                "wrong fitted layout"
            );
        } else {
            ensure!(check.get("piecewise_layout").is_none());
        }
        for split in ["train", "validation"] {
            let input = &design.splits[split];
            ensure!(
                check["inputs"][split]["rows"] == input["rows"]
                    && check["inputs"][split]["sha256"] == input["csv_sha256"]
            );
        }
        Fit::native(&self.run, root, case, &path, &check)
    }

    fn matrix(&self, root: &Path, case: Case, design: &Design, split: &str) -> Result<()> {
        let dir = case.inputs(root);
        let expected = &design.splits[split];
        let tmp = tempfile::tempdir_in(&dir)?;
        let hash = fixtures::encoded_matrix(
            &self.run.cli.bin,
            &case.model(root),
            &dir.join(format!("{split}.csv")),
            &tmp.path().join("encoded.f32"),
            design.inputs,
            serde_json::from_value(expected["rows"].clone())?,
        )?;
        ensure!(
            hash == expected["matrix_sha256"] && hash == digest(&matrix_path(&dir, split))?,
            "{case:?} {split} fitted matrix mismatch"
        );
        Ok(())
    }

    fn export(&self, root: &Path, ex: &mut Experiment, split: &str) -> Result<()> {
        let d = ex.dataset;
        let (_, labels) = inputs(
            &Path::new("examples").join(d.key()),
            split == "test",
            d.target(),
        )?;
        let target = &labels[split];
        for f in &mut ex.fits {
            let case = f.case;
            let dir = case.inputs(root);
            let input = match case.engine {
                Engine::TabRivet => dir.join(format!("{split}.csv")),
                Engine::XGBoost => matrix_path(&dir, split),
            };
            let path = case.folder(root).join(format!("{split}.csv"));
            let process = f.predict(&self.run, root, &input, &path, target.values.len())?;
            trace::export(f, split, target, &path, process)
                .with_context(|| format!("{case:?} {split}"))?;
        }
        Ok(())
    }

    fn validation(&self, root: &Path, d: Dataset) -> Result<Experiment> {
        let trees = self.run.tree.is_some();
        let mut ex = Experiment {
            dataset: d,
            designs: BTreeMap::new(),
            fits: Vec::new(),
            choices: BTreeMap::new(),
        };
        let dir = root.join(d.key());
        fs::create_dir(&dir)?;
        for encoding in DESIGNS {
            let data = dir.join(encoding.key());
            fs::create_dir(&data)?;
            let design = design::build(d, encoding, false, Some(&data))?;
            ex.designs.insert(encoding, design);
        }
        for case in d.schedule(trees) {
            let design = &ex.designs[&case.encoding];
            let fit = match case.engine {
                Engine::TabRivet => self.native(root, case, design)?,
                Engine::XGBoost => Fit::trees(&self.run, root, case, &case.inputs(root))?,
            };
            fit.check_selection(Some(root))?;
            if case.engine == Engine::TabRivet && case.seed == 42 {
                for split in ["train", "validation"] {
                    self.matrix(root, case, design, split)?;
                }
            }
            ex.fits.push(fit);
        }
        self.export(root, &mut ex, "validation")?;
        ex.choices = ex.choose(trees)?;
        ex.check(Some(root), trees, false)?;
        println!(
            "{d:?} · {} fits · validation {:?}",
            ex.fits.len(),
            ex.choices
        );
        Ok(ex)
    }

    fn test(&self, root: &Path, ex: &mut Experiment) -> Result<()> {
        for (&encoding, design) in &mut ex.designs {
            let case = Case {
                dataset: ex.dataset,
                encoding,
                engine: Engine::TabRivet,
                seed: 42,
            };
            let mut all = design::build(ex.dataset, encoding, true, Some(&case.inputs(root)))?;
            let held = all.splits.remove("test").context("missing test")?;
            ensure!(
                all == *design,
                "test preparation changed the training design"
            );
            design.splits.insert("test".into(), held);
            self.matrix(root, case, design, "test")?;
        }
        self.export(root, ex, "test")
    }
}

pub(super) fn check_files(root: &Path, ex: &Experiment) -> Result<()> {
    for f in &ex.fits {
        let c = f.case;
        let design = &ex.designs[&c.encoding];
        if c.engine == Engine::TabRivet {
            let training = design.splits["train"]["rows"]
                .as_u64()
                .context("train rows")?;
            let validation = design.splits["validation"]["rows"]
                .as_u64()
                .context("validation rows")?;
            ensure!(
                fs::read_to_string(c.recipe(root))? == c.config(design)?
                    && Fit::history(
                        c,
                        &c.folder(root),
                        training.div_ceil(c.dataset.batch() as u64),
                        validation
                    )? == f.validation_loss,
                "changed native history or config: {c:?}"
            );
            if c.seed == 42 {
                let dir = c.inputs(root);
                for (split, info) in &design.splits {
                    let csv = dir.join(format!("{split}.csv"));
                    ensure!(
                        digest(&csv)? == info["csv_sha256"]
                            && digest(&csv.with_extension("labels"))? == info["labels_sha256"]
                            && digest(&matrix_path(&dir, split))? == info["matrix_sha256"],
                        "changed inputs: {c:?} {split}"
                    );
                }
            }
        }
    }
    Ok(())
}

pub(super) fn run(library: Option<&Path>, test: bool) -> Result<PathBuf> {
    protocol()?;
    let workers = Workers {
        run: Run::new(library, test)?,
        response: Worker::rust("TabRivet", crate::build("response", true)?),
    };
    let workers_sha256 = workers.identities()?;
    let root = crate::output_dir("piecewise.")?;
    println!("Saving numerical comparison in {}", root.display());
    let mut experiments = Vec::new();
    for d in DATASETS {
        experiments.push(workers.validation(&root, d)?);
    }
    let lock = root.join("selected.json");
    let frozen = selection(&experiments, &workers_sha256);
    save(&lock, &frozen)?;
    let selection_sha256 = digest(&lock)?;
    ensure!(crate::compare::read_json(&lock)? == frozen);
    println!("Locked all validation choices at {selection_sha256}");
    let calls_sha256 = serve::run(
        &root,
        &root.join(CALLS),
        requests(&root, &experiments, library.is_some())?,
        &workers.response,
        workers.run.tree.as_ref(),
    )?;
    if test {
        for ex in &mut experiments {
            workers.test(&root, ex)?;
        }
    }
    ensure!(
        selection(&experiments, &workers_sha256) == frozen,
        "selection changed"
    );
    let trace_sha256 = trace::write(&root, &experiments, test)?;
    let spill = spill::collect(&root, &workers.run.cli)?;
    ensure!(
        workers.identities()? == workers_sha256,
        "worker changed during collection"
    );
    let study = Study {
        version: 1,
        protocol_sha256: PROTOCOL.into(),
        workers_sha256,
        include_test: test,
        experiments,
        selection_sha256,
        calls_sha256,
        trace_sha256,
        spill,
    };
    save(&root.join(FILE), &serde_json::to_value(study)?)?;
    Ok(root)
}
