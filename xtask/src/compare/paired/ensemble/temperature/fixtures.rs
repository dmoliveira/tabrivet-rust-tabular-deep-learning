//! Reproduce just the three serving inputs, with no test files or timers.
use super::{
    super::{Case, Engine, inputs},
    Data, Dataset, Record, Run, SEEDS, collect, design, digest, save, shared,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn airfoil(run: &Run, base: &Path) -> Result<Value> {
    let d = Dataset::Airfoil;
    let design = design::build(d, false)?;
    let dir = base.join(d.key());
    fs::create_dir(&dir)?;
    for file in ["train.csv", "validation.csv"] {
        fs::copy(d.source().join(file), dir.join(file))?;
    }
    let (ids, _) = inputs(&dir, false, d.target())?;
    let case = Case {
        dataset: d,
        engine: Engine::TabRivet,
        seed: SEEDS[0],
        shared: true,
    };
    let fit = collect::native_inputs(run, base, case, &design.profile, &ids)?;
    fit.check_selection(Some(base))?;
    shared::check_size(&fit, &design.profile, Some(base))?;
    collect::check_inputs(base, &fit, &design.profile, &ids)?;
    Ok(
        json!({"dataset":d, "epoch":fit.selected, "content_sha256":fit.content_sha256,
        "inputs":ids}),
    )
}

pub(crate) fn prepare(root: &Path) -> Result<()> {
    if let Some(parent) = root.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(root).with_context(|| format!("expected a new folder: {}", root.display()))?;
    let run = Run::new(None, false)?;
    let cli = digest(&run.cli.bin)?;
    let seed = SEEDS[0];
    let base = root.join(seed.to_string());
    fs::create_dir(&base)?;
    let mut models = vec![airfoil(&run, &base)?];
    for d in [Dataset::Spam, Dataset::Digits] {
        let data = Data::new(d)?;
        let case = Record::train(&run, root, &data, seed)?;
        case.check(&data, seed, Some(root))?;
        models.push(json!({"dataset":d, "epoch":case.training.selected,
            "content_sha256":case.training.content_sha256, "inputs":data.inputs,
            "temperature":case.temperature, "sidecar_sha256":digest(&case.folder(root).join("temperature.json"))?}));
    }
    ensure!(digest(&run.cli.bin)? == cli, "training executable changed");
    save(
        &root.join("models.json"),
        &json!({"cli_sha256":cli, "seed":seed, "models":models}),
    )?;
    println!("Shared models and selection inputs: {}", base.display());
    Ok(())
}
