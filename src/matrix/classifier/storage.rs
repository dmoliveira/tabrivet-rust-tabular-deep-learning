//! Inference-only SafeTensors. The digest detects damage, not forgery.
use super::{Architecture, Classifier, Shape, product};
use crate::{artifact, storage};
use anyhow::{Context, Result, ensure};
use safetensors::{
    Dtype, SafeTensors,
    tensor::{self, TensorView},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    io::Write,
    path::Path,
};

const MAX_FILE: usize = 128 << 20;
const MAX_HEADER: u64 = 2 << 20;
const KEY: &str = "tabrivet_sparse_classifier";

/// Verified inference bundle. Index `features` by CSR column and `labels`
/// by probability column. The digest identifies the bundle as loaded.
#[derive(Debug)]
pub struct Inference {
    pub model: Classifier,
    pub features: Vec<String>,
    pub labels: Vec<String>,
    pub content_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header<T> {
    version: u32,
    inputs: usize,
    // Zero denotes logistic; otherwise the width of the single ReLU layer.
    hidden: usize,
    classes: usize,
    features: T,
    labels: T,
}

fn check_names(names: &[String], count: usize, kind: &str) -> Result<()> {
    ensure!(names.len() == count, "{kind} count mismatch");
    let mut bytes = 0;
    for name in names {
        ensure!(
            (1..=256).contains(&name.len())
                && name.trim() == name
                && !name.contains(char::is_control),
            "invalid {kind} name"
        );
        bytes += name.len() + 3; // minimum JSON space per entry
        ensure!(bytes <= MAX_HEADER as usize, "oversized {kind} mapping");
    }
    // A strictly increasing vocabulary already proves uniqueness. Other
    // sparse classifiers can use arbitrary column orders; never sort them.
    if !names.is_sorted_by(|a, b| a < b) {
        let mut seen = HashSet::new();
        ensure!(
            names.iter().all(|name| seen.insert(name)),
            "duplicate {kind} name"
        );
    }
    Ok(())
}

// V1 fixes a single F32 tensor in Classifier::parameters order. Hash the
// ordered inner JSON, independent of SafeTensors key order and padding.
fn digest(header: &str, parameters: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"tabrivet-sparse-classifier-v1\0");
    for field in [header.as_bytes(), parameters] {
        hash.update((field.len() as u64).to_le_bytes());
        hash.update(field);
    }
    hex::encode(hash.finalize())
}

impl Classifier {
    /// Atomically publish a new file and return its content SHA-256.
    /// Supply unique, trimmed names (1..=256 UTF-8 bytes, no controls) in
    /// exact input and output order. Existing paths are never replaced.
    pub fn save(&self, path: &Path, features: &[String], labels: &[String]) -> Result<String> {
        let shape = self.shape();
        let n = shape.parameter_count()?;
        ensure!(self.parameters().len() == n, "parameter count mismatch");
        let size = product(n, 4)?;
        ensure!(size <= MAX_FILE, "oversized classifier");
        check_names(features, shape.features, "feature")?;
        check_names(labels, shape.classes, "label")?;
        let header = serde_json::to_string(&Header {
            version: 1,
            inputs: shape.features,
            hidden: shape.hidden(),
            classes: shape.classes,
            features,
            labels,
        })?;
        ensure!(
            header.len() <= MAX_HEADER as usize,
            "oversized classifier header"
        );
        let mut raw = Vec::new();
        raw.try_reserve_exact(size)?;
        for value in self.parameters() {
            ensure!(value.is_finite(), "non-finite weight");
            raw.extend_from_slice(&value.to_le_bytes());
        }
        let sha256 = digest(&header, &raw);
        let info = HashMap::from([
            (KEY.to_owned(), header),
            ("sha256".to_owned(), sha256.clone()),
        ]);
        let view = TensorView::new(Dtype::F32, vec![n], &raw)?;
        let bytes = tensor::serialize([("parameters", view)], Some(info))?;
        ensure!(
            bytes.len() <= MAX_FILE && u64::from_le_bytes(bytes[..8].try_into()?) <= MAX_HEADER,
            "classifier file or header too large"
        );
        storage::atomic(path, false, |file| Ok(file.write_all(&bytes)?))?;
        Ok(sha256)
    }

    /// Verify a file of at most `max_bytes` (hard cap 128 MiB, including
    /// a 2 MiB header cap). Decoding also allocates the model and strings.
    pub fn load(path: &Path, max_bytes: usize) -> Result<Inference> {
        let bytes = artifact::read_bounded(path, max_bytes.min(MAX_FILE) as u64, MAX_HEADER)?;
        let (len, metadata) = SafeTensors::read_metadata(&bytes)?;
        let info = metadata.metadata().as_ref().context("missing metadata")?;
        let header = info.get(KEY).context("not a sparse classifier")?;
        ensure!(info.len() == 2, "unexpected classifier metadata");
        let raw = &bytes[8 + len..];
        let content_sha256 = digest(header, raw);
        ensure!(
            info.get("sha256") == Some(&content_sha256),
            "classifier checksum mismatch"
        );

        let h: Header<Vec<String>> = serde_json::from_str(header)?;
        ensure!(h.version == 1, "unsupported classifier version");
        let shape = Shape {
            features: h.inputs,
            classes: h.classes,
            architecture: match h.hidden {
                0 => Architecture::Logistic,
                hidden => Architecture::Relu { hidden },
            },
        };
        let n = shape.parameter_count()?;
        let view = metadata.info("parameters").context("missing parameters")?;
        ensure!(
            metadata.tensors().len() == 1 && view.dtype == Dtype::F32 && view.shape == [n],
            "invalid classifier tensors"
        );
        check_names(&h.features, shape.features, "feature")?;
        check_names(&h.labels, shape.classes, "label")?;
        let mut weights = Vec::new();
        weights.try_reserve_exact(n)?;
        weights.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        );
        Ok(Inference {
            model: Self::from_parameters(shape, weights)?,
            features: h.features,
            labels: h.labels,
            content_sha256,
        })
    }
}

#[cfg(test)]
mod tests;
