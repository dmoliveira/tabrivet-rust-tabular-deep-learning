//! A split planner or vocabulary check can use the training source alone.
//! A regular fit still needs two distinct input files.
use crate::config::{Config, Data, Model, Schema, Training, read_recipe, resolve_csv};
use anyhow::Result;
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    train: PathBuf,
    // Accept full recipes too. Check the field type but do not resolve it.
    #[serde(default, rename = "validation")]
    _external: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    version: u32,
    data: Source,
    schema: Schema,
    #[serde(default)]
    model: Model,
    #[serde(default)]
    training: Training,
}

/// Internal template. The splitters replace the paths before fitting;
/// vocabulary inspection reads only the resolved training path.
pub(super) fn load(path: &Path) -> Result<Config> {
    let (recipe, base) = read_recipe::<Recipe>(path)?;
    Ok(Config {
        version: recipe.version,
        data: Data {
            train: resolve_csv(&base, &recipe.data.train)?,
            validation: "validation.csv".into(),
        },
        schema: recipe.schema,
        model: recipe.model,
        training: recipe.training,
    })
}
