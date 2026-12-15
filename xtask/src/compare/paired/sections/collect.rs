//! Fit in separate processes. Seal every selection before reading test
//! rows. Use one CLI transform per split for all tree fits and exports.
use super::{
    super::{Run, fixtures, invoke, matrix_path, save},
    Case, Design, Engine, Export, FILE, Fit, PROTOCOL, Plan, Policy, Score, Study, TRACE, WIDTH,
    cases, digest, scoring_splits, sha, trace,
};
use anyhow::{Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

struct Experiment {
    run: Run,
    root: PathBuf,
    data: Design,
}

impl Experiment {
    fn write_split(&self, split: &str) -> Result<()> {
        let path = self.root.join(format!("{split}.csv"));
        fs::write(path, &self.data.splits[split].csv)?;
        Ok(())
    }

    fn transform(&self, split: &str, model: &Path) -> Result<()> {
        let actual = fixtures::matrix(
            &self.run.cli.bin,
            model,
            &self.root.join(format!("{split}.csv")),
            &matrix_path(&self.root, split),
            WIDTH,
            &self.data.splits[split].labels(),
        )?;
        ensure!(actual == self.data.info["splits"][split]["matrix_sha256"]);
        Ok(())
    }

    fn native(&self, case: Case) -> Result<Fit> {
        let yaml = case.recipe(&self.root);
        fs::write(&yaml, self.data.yaml(case.seed, case.policy)?)?;
        let cli = &self.run.cli;
        let check = invoke(cli.command().arg("check").arg(&yaml))?;
        let expected = &self.data.info;
        ensure!(
            check["profile"] == expected["profile"],
            "unexpected fitted input channels"
        );
        for split in ["train", "validation"] {
            for key in ["rows", "sha256"] {
                ensure!(check["inputs"][split][key] == expected["splits"][split][key]);
            }
        }
        if let Some(column) = case.policy.column() {
            let weights = &check["row_weights"];
            let effective = if case.policy == Policy::Section {
                &expected["effective_rows"]
            } else {
                &expected["splits"]["train"]["rows"]
            };
            ensure!(
                weights["column"] == column
                    && weights["zero_rows"] == 0
                    && weights["positive_rows"] == expected["splits"]["train"]["rows"]
                    && weights["effective_rows"].as_f64() == effective.as_f64(),
                "incorrect weight summary"
            );
        } else {
            ensure!(check.get("row_weights").is_none());
        }
        Fit::native(&self.run, &self.root, case, &yaml, &check)
    }

    fn export(&self, fit: &Fit, split: &str) -> Result<(Export, Vec<u8>)> {
        let case = fit.case;
        let path = case.folder(&self.root).join(format!("{split}.csv"));
        let input = match case.engine {
            Engine::TabRivet => self.root.join(format!("{split}.csv")),
            Engine::XGBoost => matrix_path(&self.root, split),
        };
        let rows = &self.data.splits[split].rows;
        let process = fit.predict(&self.run, &self.root, &input, &path, rows.len())?;
        let bytes = trace::encode(&path, rows)?;
        let score = Score::read(&bytes, rows)?;
        Ok((
            Export {
                process,
                score,
                csv_sha256: digest(&path)?,
                trace_sha256: sha(&bytes),
            },
            bytes,
        ))
    }
}

pub(super) fn run(library: Option<&Path>, test: bool) -> Result<PathBuf> {
    ensure!(digest(Path::new("benchmarks/sections-protocol.md"))? == PROTOCOL);
    let mut ex = Experiment {
        run: Run::new(library, test)?,
        data: Design::new()?,
        root: crate::output_dir("sections.")?,
    };
    let root = &ex.root;
    println!("Saving section comparison in {}", root.display());
    let workers = ex.run.workers()?;
    let trees = ex.run.tree.is_some();
    for split in ["train", "validation"] {
        ex.write_split(split)?;
    }
    for (column, bytes) in &ex.data.weights {
        fs::write(root.join(format!("{column}.f32")), bytes)?;
    }
    let mut fits = Vec::new();
    for case in cases(trees) {
        println!(
            "Fitting {:?} · {:?} · seed {}",
            case.engine, case.policy, case.seed
        );
        let fit = match case.engine {
            Engine::TabRivet => ex.native(case)?,
            Engine::XGBoost => Fit::trees(&ex.run, root, case, root)?,
        };
        fit.check_selection(Some(root))?;
        fit.check_control(&fits)?;
        if fits.is_empty() && trees {
            let model = case.model(root);
            for split in ["train", "validation"] {
                ex.transform(split, &model)?;
            }
            ex.data.check_files(root, trees)?;
        }
        fits.push(fit);
    }
    save(
        &root.join("selected.json"),
        &json!({"workers_sha256":workers, "fits":fits}),
    )?;
    println!(
        "Saved {} selections. Checking validation exports.",
        fits.len()
    );
    // Hold the compact records, not all 17 probabilities, until the controls pass.
    let mut traces = vec![Vec::new(); fits.len()];
    for split in scoring_splits(test) {
        if split == "test" {
            ex.data.add_test()?;
            ex.write_split(split)?;
            if trees {
                ex.transform(split, &fits[0].case.model(root))?;
            }
        }
        for (i, fit) in fits.iter_mut().enumerate() {
            let (export, bytes) = ex.export(fit, split)?;
            fit.exports.insert(split.to_string(), export);
            traces[i].extend(bytes);
            fit.check_validation()?;
        }
        for fit in &fits {
            fit.check_control(&fits)?;
        }
    }
    ex.data.check_files(root, trees)?;
    ensure!(workers == ex.run.workers()?, "worker changed during study");
    let file = root.join(TRACE);
    let mut out = GzEncoder::new(
        BufWriter::new(fs::File::create_new(&file)?),
        Compression::fast(),
    );
    for trace in traces {
        out.write_all(&trace)?;
    }
    out.finish()?.flush()?;
    let study = Study {
        version: 1,
        protocol_sha256: PROTOCOL.into(),
        workers_sha256: workers,
        design: ex.data.info,
        include_test: test,
        fits,
        trace_sha256: digest(&file)?,
    };
    save(&root.join(FILE), &serde_json::to_value(&study)?)?;
    Ok(ex.root)
}
