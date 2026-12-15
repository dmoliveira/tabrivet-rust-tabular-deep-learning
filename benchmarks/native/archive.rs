//! Shared by the comparison driver and the inference-only verifier.
use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use std::{fs::File, io::BufReader, path::Path};

/// Read one complete JSON document, including the check for trailing data.
/// serde_json reads a byte at a time. Buffer the file, not the whole archive.
pub fn document<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<T> {
    let path = path.as_ref();
    let file = File::open(path).with_context(|| path.display().to_string())?;
    serde_json::from_reader(BufReader::new(file)).with_context(|| path.display().to_string())
}
