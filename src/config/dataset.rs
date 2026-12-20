//! Shared by the SDK, CLI and standalone dataset preparation tools.
use anyhow::{Context, Result, ensure};
use std::{
    env,
    path::{Component, Path, PathBuf},
};

pub(crate) fn configured_root() -> Result<Option<PathBuf>> {
    let Some(root) = env::var_os("TABRIVET_DATA_ROOT").map(PathBuf::from) else {
        return Ok(None);
    };
    // Don't create the mount point or fall back to local storage if a
    // removable drive is disconnected.
    ensure!(
        root.is_absolute() && root.is_dir(),
        "TABRIVET_DATA_ROOT must be an existing absolute directory; check the mounted drive"
    );
    Ok(Some(root))
}

/// Expand a leading `@data/` using the `TABRIVET_DATA_ROOT` directory.
///
/// Use this with SDKs that take a file path directly. Loading a recipe
/// already expands the marker in its train and validation paths. Ordinary
/// relative and absolute paths pass through without consulting the environment.
/// The marker requires an existing absolute root and accepts child paths
/// without `..`. It does not expand shell variables or restrict symlinks.
///
/// ```no_run
/// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
/// let test = tabrivet::config::dataset_path("@data/bike/test.csv")?;
/// let scores = model.evaluate(&test, 512)?;
/// # Ok(()) }
/// ```
pub fn dataset_path(input: impl AsRef<Path>) -> Result<PathBuf> {
    let input = input.as_ref();
    let Ok(relative) = input.strip_prefix("@data") else {
        return Ok(input.to_owned());
    };
    ensure!(
        relative
            .components()
            .all(|part| matches!(part, Component::Normal(_))),
        "expected a path under @data without parent components"
    );
    let root = configured_root()?.context("set TABRIVET_DATA_ROOT to use @data paths")?;
    Ok(root.join(relative))
}
