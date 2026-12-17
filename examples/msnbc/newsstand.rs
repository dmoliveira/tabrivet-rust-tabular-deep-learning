//! The two newsstand examples share the same model order and CSV layout.
use anyhow::{Result, ensure};
use std::{fs::File, path::Path};
use tabrivet::{Ensemble, Task};

pub fn open(trial: &Path) -> Result<(Ensemble, csv::Reader<File>)> {
    let paths = [42, 7, 123].map(|s| trial.join(format!("seed-{s}/best.safetensors")));
    let models = Ensemble::load(&paths)?;
    let schema = &models.profile().schema;
    let mut file = csv::Reader::from_path("examples/msnbc/validation.csv")?;
    let inputs = [
        "lag5",
        "lag4",
        "lag3",
        "lag2",
        "lag1",
        "distinct",
        "switches",
        "streak",
        "last_count",
    ];
    ensure!(
        schema.task == Task::Multiclass
            && schema.classes == Some(17)
            && schema.target == "next"
            && schema.categorical == inputs[..5]
            && schema.features == inputs[5..]
            && file
                .headers()?
                .iter()
                .eq(inputs.into_iter().chain(["next"])),
        "expected the MSNBC next-section recipe and validation columns"
    );
    Ok((models, file))
}
