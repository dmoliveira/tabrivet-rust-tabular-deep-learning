//! Inference-only SafeTensors. The digest detects damage, not forgery.
use super::{Architecture, Classifier, Shape, product};
use crate::{artifact, storage};
use anyhow::{Context, Result, ensure};
use safetensors::{
    Dtype,
    tensor::{Metadata, TensorInfo},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    io::{Read, Write},
    path::Path,
};

const MAX_FILE: usize = 128 << 20;
const MAX_HEADER: u64 = 2 << 20;
const KEY: &str = "tabrivet_sparse_classifier";
const VERSION: u32 = 1;
// At most 64 KiB of parameter staging on every path, separate from metadata.
const BLOCK: usize = 16_384;

/// Verified inference bundle. Index `features` by CSR column and `labels`
/// by probability column. The digest identifies the bundle as loaded.
#[derive(Debug)]
pub struct Inference {
    pub model: Classifier,
    pub features: Vec<String>,
    pub labels: Vec<String>,
    pub content_sha256: String,
}

/// Verified sparse model mappings without the parameter vector. Use
/// [`Classifier::inspect`] to check a file without preparing it for scoring.
#[derive(Debug)]
pub struct Inspection {
    pub version: u32,
    pub shape: Shape,
    /// Names in exact matrix column order.
    pub features: Vec<String>,
    /// Names in probability order.
    pub labels: Vec<String>,
    /// Total file length including the SafeTensors envelope.
    pub artifact_bytes: usize,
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
fn digest_start(header: &str, bytes: usize) -> Sha256 {
    let mut hash = Sha256::new();
    hash.update(b"tabrivet-sparse-classifier-v1\0");
    hash.update((header.len() as u64).to_le_bytes());
    hash.update(header.as_bytes());
    hash.update((bytes as u64).to_le_bytes());
    hash
}

fn encode<'a>(block: &[f32], buffer: &'a mut [u8]) -> &'a [u8] {
    let bytes = &mut buffer[..size_of_val(block)];
    for (dst, &value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(block) {
        *dst = value.to_le_bytes();
    }
    bytes
}

fn envelope(header: String, sha256: &str, count: usize) -> Result<Vec<u8>> {
    let info = HashMap::from([
        (KEY.to_owned(), header),
        ("sha256".to_owned(), sha256.to_owned()),
    ]);
    let tensor = TensorInfo {
        dtype: Dtype::F32,
        shape: vec![count],
        data_offsets: (0, product(count, 4)?),
    };
    let metadata = Metadata::new(Some(info), vec![("parameters".into(), tensor)])?;
    let mut bytes = serde_json::to_vec(&metadata)?;
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    ensure!(
        bytes.len() <= MAX_HEADER as usize && 8 + bytes.len() + metadata.data_len() <= MAX_FILE,
        "classifier file or header too large"
    );
    Ok(bytes)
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
            version: VERSION,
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
        // The header contains the digest. Walk the immutable weights twice
        // rather than retaining a serialized tensor and a second full file.
        let mut hash = digest_start(&header, size);
        let mut buffer = vec![0; n.min(BLOCK) * 4];
        for block in self.parameters().chunks(BLOCK) {
            ensure!(block.iter().all(|v| v.is_finite()), "non-finite weight");
            hash.update(encode(block, &mut buffer));
        }
        let sha256 = hex::encode(hash.finalize());
        let metadata = envelope(header, &sha256, n)?;
        storage::atomic(path, false, |file| {
            file.write_all(&(metadata.len() as u64).to_le_bytes())?;
            file.write_all(&metadata)?;
            for block in self.parameters().chunks(BLOCK) {
                file.write_all(encode(block, &mut buffer))?;
            }
            Ok(())
        })?;
        Ok(sha256)
    }

    /// Check the same size, shape, mappings, finite weights and SHA-256 as
    /// [`Self::load`]. Read every weight, retaining at most 64 KiB of the
    /// payload in addition to the header and decoded names.
    pub fn inspect(path: &Path, max_bytes: usize) -> Result<Inspection> {
        read(path, max_bytes, None)
    }

    /// Verify a file of at most `max_bytes` (hard cap 128 MiB, including
    /// a 2 MiB header cap). Decode directly into the final weight vector.
    pub fn load(path: &Path, max_bytes: usize) -> Result<Inference> {
        let mut weights = Vec::new();
        let info = read(path, max_bytes, Some(&mut weights))?;
        Ok(Inference {
            model: Self::from_parameters(info.shape, weights)?,
            features: info.features,
            labels: info.labels,
            content_sha256: info.content_sha256,
        })
    }
}

fn read(path: &Path, max_bytes: usize, mut weights: Option<&mut Vec<f32>>) -> Result<Inspection> {
    let (mut file, size) = artifact::open_bounded(path, max_bytes.min(MAX_FILE) as u64)?;
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    let len = u64::from_le_bytes(prefix);
    ensure!(
        len <= MAX_HEADER && len <= size - 8,
        "invalid classifier header size"
    );
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes)?;
    // SafeTensors Metadata validates shapes, offsets and contiguity. Also
    // require the exact payload length on disk before reserving any weights.
    let metadata: Metadata =
        serde_json::from_str(std::str::from_utf8(&bytes)?).context("invalid SafeTensors header")?;
    drop(bytes);
    let info = metadata.metadata().as_ref().context("missing metadata")?;
    let header = info.get(KEY).with_context(|| {
        if info.contains_key("tabrivet") {
            "expected a sparse classifier; for a tabular model use `inspect`"
        } else {
            "not a sparse classifier"
        }
    })?;
    ensure!(info.len() == 2, "unexpected classifier metadata");
    let h: Header<Vec<String>> = serde_json::from_str(header)?;
    ensure!(h.version == VERSION, "unsupported classifier version");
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
        metadata.data_len() == (size - len - 8) as usize
            && metadata.tensors().len() == 1
            && view.dtype == Dtype::F32
            && view.shape == [n],
        "invalid classifier tensors"
    );
    check_names(&h.features, shape.features, "feature")?;
    check_names(&h.labels, shape.classes, "label")?;
    let mut hash = digest_start(header, metadata.data_len());
    if let Some(dst) = &mut weights {
        dst.try_reserve_exact(n)?;
    }
    let mut buffer = vec![0; n.min(BLOCK) * 4];
    for start in (0..n).step_by(BLOCK) {
        let chunk = &mut buffer[..(n - start).min(BLOCK) * 4];
        file.read_exact(chunk)?;
        hash.update(&*chunk);
        let mut values = chunk
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes);
        if let Some(dst) = &mut weights {
            // from_parameters checks finiteness on the decoded vector.
            dst.extend(values);
        } else {
            ensure!(values.all(f32::is_finite), "non-finite weight");
        }
    }
    ensure!(file.read(&mut [0])? == 0, "file changed during read");
    let content_sha256 = hex::encode(hash.finalize());
    ensure!(
        info.get("sha256") == Some(&content_sha256),
        "classifier checksum mismatch"
    );
    Ok(Inspection {
        version: h.version,
        shape,
        features: h.features,
        labels: h.labels,
        artifact_bytes: size as usize,
        content_sha256,
    })
}

#[cfg(test)]
mod tests;
