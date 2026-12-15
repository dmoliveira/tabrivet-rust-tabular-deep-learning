//! Separate all preparation, checks and validation selection from timed
//! processes. Prepare the final window only after the global lock exists.
use super::{
    super::{Run, Worker, fixtures, invoke, matrix_path, save},
    Args, Case, DATASETS, Dataset, Engine, Experiment, FILE, Fit, Input, Method, PROTOCOL, Plan,
    Study, TRACE, atlas, digest, serve, trace,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct Workers {
    run: Run,
    playbook: Worker,
    response: Worker,
}

impl Workers {
    fn hashes(&self) -> Result<Value> {
        let mut hashes = self.run.workers()?;
        hashes["playbook"] = json!(digest(&self.playbook.bin)?);
        hashes["response"] = json!(digest(&self.response.bin)?);
        Ok(hashes)
    }

    fn prepare(&self, d: Dataset, dir: &Path, test: bool) -> Result<()> {
        if d == Dataset::Restaurants {
            fs::create_dir(dir)?;
            for name in ["ranking.yaml", "train.csv", "validation.csv"]
                .into_iter()
                .chain(test.then_some("test.csv"))
            {
                fs::copy(d.source().join(name), dir.join(name))?;
            }
        } else {
            // The atlas also builds Web votes. Use only the base inputs here.
            let mut cmd = self.playbook.command();
            cmd.args(["--only", d.key(), "--prepare"]).arg(dir);
            if test {
                cmd.arg("--test");
            }
            crate::run(&mut cmd)?;
        }
        ensure!(digest(&dir.join("ranking.yaml"))? == d.recipe());
        Ok(())
    }

    fn input(&self, root: &Path, ex: &mut Experiment, split: &str) -> Result<trace::Labels> {
        let d = ex.dataset;
        let dir = root.join(d.key());
        let csv = dir.join(format!("{split}.csv"));
        let labels = trace::Labels::read(d, split, &csv)?;
        let groups = csv.with_extension("groups");
        fs::write(&groups, labels.sizes())?;
        let (rows, groups_count, eligible) = d.counts(split)?;
        // One train-fitted profile across all six native runs. Reuse the
        // exact same channel order and float32 values in the tree worker.
        let case = ex.fit(Method::Uniform, 42)?.case;
        let tmp = tempfile::tempdir_in(&dir)?;
        let matrix = tmp.path().join("encoded.f32");
        let matrix_sha256 = fixtures::matrix(
            &self.run.cli.bin,
            &case.model(root),
            &csv,
            &matrix,
            d.width(),
            &labels.labels(),
        )?;
        fs::rename(&matrix, matrix_path(&dir, split))?;
        let input = Input {
            rows,
            groups: groups_count,
            eligible,
            matrix_sha256,
            csv_sha256: digest(&csv)?,
            groups_sha256: digest(&groups)?,
            labels_sha256: digest(&csv.with_extension("labels"))?,
        };
        ensure!(ex.inputs.insert(split.to_owned(), input).is_none());
        Ok(labels)
    }

    fn export(
        &self,
        root: &Path,
        ex: &mut Experiment,
        split: &str,
        labels: &trace::Labels,
        writer: &mut trace::Writer,
    ) -> Result<()> {
        let dir = root.join(ex.dataset.key());
        writer.line(labels)?;
        for fit in &mut ex.fits {
            let input = match fit.case.engine() {
                Engine::TabRivet => dir.join(format!("{split}.csv")),
                Engine::XGBoost => matrix_path(&dir, split),
            };
            let output = fit.case.folder(root).join(format!("{split}.csv"));
            let timing = fit.predict(&self.run, root, &input, &output, ex.inputs[split].rows)?;
            writer.export(&output, fit, labels, timing)?;
        }
        Ok(())
    }

    fn validation(
        &self,
        root: &Path,
        d: Dataset,
        writer: &mut trace::Writer,
    ) -> Result<Experiment> {
        let dir = root.join(d.key());
        self.prepare(d, &dir, false)?;
        let check = invoke(
            self.run
                .cli
                .command()
                .arg("check")
                .arg(dir.join("ranking.yaml")),
        )?;
        ensure!(
            check["ranking_pairs"]["sampled_queries"] == 0
                && super::super::width(&check["profile"])? == d.width()
        );
        let mut ex = Experiment {
            dataset: d,
            recipe_sha256: d.recipe().into(),
            sources: atlas::compact_inputs(d.key(), false)?,
            profile: check["profile"].clone(),
            inputs: BTreeMap::new(),
            fits: Vec::new(),
            selected: Method::Uniform,
            prefix_sha256: String::new(),
        };
        let trees = self.run.tree.is_some();
        for case in d.cases(false) {
            println!("Fitting {} · {}", d.title(), case.name());
            let yaml = dir.join(format!("{}.yaml", case.name()));
            fs::write(&yaml, case.yaml()?)?;
            let fit = Fit::native(&self.run, root, case, &yaml, &check)?;
            fit.check_selection(Some(root))?;
            ex.fits.push(fit);
        }
        self.input(root, &mut ex, "train")?;
        let labels = self.input(root, &mut ex, "validation")?;
        for (split, input) in &ex.inputs {
            ensure!(
                check["inputs"][split]
                    == json!({"rows":input.rows,"groups":input.groups,"sha256":input.csv_sha256}),
                "training inputs changed"
            );
        }
        if trees {
            for seed in super::SEEDS {
                let case = Case {
                    dataset: d,
                    method: Method::XGBoost,
                    seed,
                };
                println!("Fitting {} · {}", d.title(), case.name());
                let fit = Fit::trees(&self.run, root, case, &dir)?;
                fit.check_selection(Some(root))?;
                ex.fits.push(fit);
            }
        }
        self.export(root, &mut ex, "validation", &labels, writer)?;
        ex.selected = ex.choose()?;
        ex.prefix_sha256 = serve::prefix(&dir, d, true)?;
        ex.check(Some(root), trees, false)?;
        println!("{} · validation selected {:?}", d.title(), ex.selected);
        Ok(ex)
    }

    fn test(&self, root: &Path, ex: &mut Experiment, writer: &mut trace::Writer) -> Result<()> {
        let d = ex.dataset;
        let dir = root.join(d.key());
        let temporary = tempfile::tempdir_in(root)?;
        let prepared = temporary.path().join(d.key());
        self.prepare(d, &prepared, true)?;
        for split in ["train", "validation"] {
            ensure!(
                digest(&prepared.join(format!("{split}.csv")))? == ex.inputs[split].csv_sha256,
                "including test changed {split}"
            );
        }
        fs::rename(prepared.join("test.csv"), dir.join("test.csv"))?;
        ex.sources = atlas::compact_inputs(d.key(), true)?;
        let labels = self.input(root, ex, "test")?;
        self.export(root, ex, "test", &labels, writer)
    }
}

pub(super) fn check_files(root: &Path, ex: &Experiment) -> Result<()> {
    let dir = root.join(ex.dataset.key());
    ensure!(digest(&dir.join("ranking.yaml"))? == ex.recipe_sha256);
    for f in &ex.fits {
        if f.case.engine() == Engine::TabRivet {
            ensure!(
                fs::read_to_string(dir.join(format!("{}.yaml", f.case.name())))?
                    == f.case.yaml()?
            );
            ensure!(
                Fit::history(
                    f.case,
                    &f.case.folder(root),
                    ex.inputs["train"].groups as u64,
                    ex.inputs["validation"].rows as u64,
                )? == f.validation_loss,
                "epoch log differs from archived history for {:?}",
                f.case
            );
        }
    }
    for (split, i) in &ex.inputs {
        let csv = dir.join(format!("{split}.csv"));
        ensure!(
            digest(&csv)? == i.csv_sha256
                && digest(&csv.with_extension("labels"))? == i.labels_sha256
                && digest(&csv.with_extension("groups"))? == i.groups_sha256
                && digest(&matrix_path(&dir, split))? == i.matrix_sha256,
            "changed {split} inputs"
        );
    }
    ensure!(
        serve::prefix(&dir, ex.dataset, false)? == ex.prefix_sha256,
        "changed serving inputs"
    );
    Ok(())
}

pub(super) fn run(args: Args) -> Result<PathBuf> {
    ensure!(digest(Path::new("benchmarks/rank-weighting-protocol.md"))? == PROTOCOL);
    let workers = Workers {
        run: Run::new(args.xgboost.as_deref(), args.include_test)?,
        playbook: Worker::rust("Playbook", crate::build("playbook", true)?),
        response: Worker::rust("TabRivet", crate::build("response", true)?),
    };
    let root = crate::output_dir("rank-weighting.")?;
    println!("Saving ranking comparison in {}", root.display());
    let mut study = Study {
        version: 1,
        protocol_sha256: PROTOCOL.into(),
        workers_sha256: workers.hashes()?,
        include_test: args.include_test,
        experiments: Vec::new(),
        selection_sha256: String::new(),
        trace_sha256: String::new(),
        calls_sha256: String::new(),
    };
    let mut writer = trace::Writer::new(&root.join(TRACE))?;
    for d in DATASETS {
        if args.dataset.is_none_or(|only| only == d) {
            study
                .experiments
                .push(workers.validation(&root, d, &mut writer)?);
        }
    }
    let lock = root.join("selected.json");
    save(&lock, &study.selection())?;
    study.selection_sha256 = digest(&lock)?;
    println!("Locked all choices at {}", study.selection_sha256);
    study.calls_sha256 = serve::run(&root, &study, &workers.response, workers.run.tree.as_ref())?;
    if args.include_test {
        for ex in &mut study.experiments {
            println!("Scoring {} · test", ex.dataset.title());
            workers.test(&root, ex, &mut writer)?;
        }
    }
    study.trace_sha256 = writer.finish(&root.join(TRACE))?;
    ensure!(
        study.workers_sha256 == workers.hashes()?,
        "workers changed during comparison"
    );
    save(&root.join(FILE), &serde_json::to_value(study)?)?;
    Ok(root)
}
