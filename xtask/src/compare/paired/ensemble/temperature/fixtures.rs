//! Reproduce the serving inputs, with no test files or timers.
use super::{
    super::{Case, Engine, inputs, quality},
    Data, Dataset, Fit, Record, Run, SEEDS, builds, collect, design, digest, json_digest,
    predictions, save, scores, sha256, shared, valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, path::Path};

const FILE: &str = "fits.json.gz";

// Keep the histories and calibration exports so an inference benchmark can
// verify epoch decisions and calibration again, without running the trainer.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare::paired::ensemble) struct Fits {
    pub cli_sha256: String,
    #[serde(deserialize_with = "Option::deserialize")]
    airfoil: Option<Fit>,
    classifiers: [Record; 2],
}

fn airfoil_case() -> Case {
    Case {
        dataset: Dataset::Airfoil,
        engine: Engine::TabRivet,
        seed: SEEDS[0],
        shared: true,
    }
}

fn airfoil(run: &Run, base: &Path) -> Result<Fit> {
    let d = Dataset::Airfoil;
    let design = design::build(d, false)?;
    let dir = base.join(d.key());
    fs::create_dir(&dir)?;
    for file in ["train.csv", "validation.csv"] {
        fs::copy(d.source().join(file), dir.join(file))?;
    }
    let (ids, _) = inputs(&dir, false, d.target())?;
    collect::native_inputs(run, base, airfoil_case(), &design.profile, &ids)
}

impl Fits {
    pub fn shared_files(&self) -> impl Iterator<Item = (&'static str, &str)> {
        self.airfoil
            .iter()
            .map(|fit| ("airfoil", fit.model_sha256.as_str()))
            .chain(self.classifier_files())
    }

    pub fn classifier_files(&self) -> impl Iterator<Item = (&'static str, &str)> {
        self.classifiers
            .iter()
            .map(|r| (r.dataset.key(), r.training.model_sha256.as_str()))
    }

    pub fn selection(&self, d: Dataset) -> &str {
        &self.classifiers[usize::from(d == Dataset::Digits)].selection
    }

    pub fn read(root: &Path) -> Result<Self> {
        builds::read_bounded(root, FILE, "", 2 << 20)
    }

    pub fn check(&self, root: Option<&Path>, classifiers_only: bool) -> Result<Value> {
        ensure!(
            self.airfoil.is_none() == classifiers_only,
            "wrong fixture set"
        );
        let (manifest, fitted) = self.verify(root)?;
        if let Some(dir) = root {
            ensure!(
                fs::read(dir.join("models.json"))? == serde_json::to_vec_pretty(&manifest)?
                    && json_digest(&Self::read(dir)?)? == json_digest(self)?,
                "shared fixture manifest or fits changed"
            );
        }
        let mut manifest = manifest;
        for (i, hash) in fitted.into_iter().enumerate() {
            manifest["models"][i]["fitted_sha256"] = hash.into();
        }
        Ok(manifest)
    }

    fn verify(&self, root: Option<&Path>) -> Result<(Value, Vec<String>)> {
        let seed = SEEDS[0];
        ensure!(valid_hash(&self.cli_sha256), "invalid training CLI");
        let mut fitted = Vec::new();
        let mut models = Vec::new();
        if let Some(fit) = &self.airfoil {
            let base = root.map(|p| p.join(seed.to_string()));
            let d = Dataset::Airfoil;
            ensure!(
                fit.case == airfoil_case() && fit.exports.is_empty(),
                "invalid Airfoil fit"
            );
            let design = design::build(d, false)?;
            let (ids, _) = inputs(&d.source(), false, d.target())?;
            fit.check_selection(base.as_deref())?;
            shared::check_size(fit, &design.profile, base.as_deref())?;
            if let Some(base) = base {
                ensure!(inputs(&base.join(d.key()), false, d.target())?.0 == ids);
                collect::check_inputs(&base, fit, &design.profile, &ids)?;
            }
            fitted.push(design.splits["validation"].matrix_sha256.clone());
            models.push(json!({"dataset":d,"epoch":fit.selected,
                "content_sha256":fit.content_sha256, "inputs":ids}));
        }
        for (case, d) in self
            .classifiers
            .iter()
            .zip([Dataset::Spam, Dataset::Digits])
        {
            let data = Data::new(d)?;
            ensure!(case.test.is_none(), "test export in serving fixtures");
            case.check(&data, seed, root)?;
            fitted.push(data.selection_matrix()?);
            let sidecar = serde_json::to_vec_pretty(&case.temperature)?;
            models.push(json!({"dataset":d, "epoch":case.training.selected,
                "content_sha256":case.training.content_sha256, "inputs":data.inputs,
                "temperature":case.temperature, "sidecar_sha256":sha256(&sidecar[..])?}));
        }
        Ok((
            json!({"cli_sha256":self.cli_sha256, "seed":seed, "models":models}),
            fitted,
        ))
    }

    pub fn check_full(&self, d: Dataset, n: usize, csv: &str, scaled: Option<&str>) -> Result<()> {
        if d == Dataset::Airfoil {
            let (_, labels) = inputs(&d.source(), false, d.target())?;
            let y = &labels["validation"];
            let p = predictions::predictions(csv.as_bytes(), y.values.len(), 0)?;
            quality::score(
                d,
                y,
                &p,
                Some(self.airfoil.as_ref().context("missing Airfoil fit")?),
            )?;
        } else {
            let case = &self.classifiers[usize::from(d == Dataset::Digits)];
            ensure!(case.selection == csv, "changed selection export");
            let k = d.classes();
            let adjusted = scaled.context("missing calibrated probabilities")?;
            let t = case.temperature.parameters.temperature;
            ensure!(t != 1. || csv == adjusted, "identity changed output");
            scores::check_power(
                &predictions::predictions(csv.as_bytes(), n, k)?,
                &predictions::predictions(adjusted.as_bytes(), n, k)?,
                k,
                t,
            )?;
        }
        Ok(())
    }
}

pub(crate) fn prepare(root: &Path, classifiers_only: bool) -> Result<()> {
    if let Some(parent) = root.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(root).with_context(|| format!("expected a new folder: {}", root.display()))?;
    let run = Run::new(None, false)?;
    let cli = digest(&run.cli.bin)?;
    let seed = SEEDS[0];
    let base = root.join(seed.to_string());
    fs::create_dir(&base)?;
    let train = |d| Record::train(&run, root, &Data::new(d)?, seed);
    let fits = Fits {
        cli_sha256: cli,
        airfoil: (!classifiers_only)
            .then(|| airfoil(&run, &base))
            .transpose()?,
        classifiers: [train(Dataset::Spam)?, train(Dataset::Digits)?],
    };
    ensure!(
        digest(&run.cli.bin)? == fits.cli_sha256,
        "training executable changed"
    );
    let (manifest, _) = fits.verify(Some(root))?;
    builds::save(&root.join(FILE), &fits)?;
    save(&root.join("models.json"), &manifest)?;
    println!("Shared models and selection inputs: {}", base.display());
    Ok(())
}
