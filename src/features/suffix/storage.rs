//! Portable, checksummed SafeTensors for the frozen tables. A model fits
//! multiple smoothing strengths, so the strength is a prediction setting.
use super::{MAX_ORDER, SuffixModel, SuffixSource, check_ids};
use crate::{artifact, storage};
use anyhow::{Context, Result, ensure};
use safetensors::{
    Dtype, SafeTensors,
    tensor::{self, TensorView},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, io::Write, path::Path};

const HEADER: u64 = 16 << 10;
const LIMIT: usize = 64 << 20;
const FIELDS: [(&str, Dtype); 5] = [
    ("child_offsets", Dtype::U32),
    ("events", Dtype::U8),
    ("outcome_offsets", Dtype::U32),
    ("labels", Dtype::U8),
    ("counts", Dtype::U32),
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    states: usize,
    order: usize,
    source: Option<SuffixSource>,
}

// Typed, one-dimensional fields in the exact order above, independent of
// the order in which a SafeTensors implementation writes metadata keys.
fn digest(header: &str, fields: &[&[u8]; 5]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"tabrivet-suffix-v1\0");
    for field in std::iter::once(header.as_bytes()).chain(fields.iter().copied()) {
        hash.update((field.len() as u64).to_le_bytes());
        hash.update(field);
    }
    hex::encode(hash.finalize())
}

impl SuffixModel {
    /// Write the counts to a new SafeTensors file and return their content
    /// SHA-256. Supports up to 64 MiB of packed tables. Retain the mapping
    /// of event IDs to names separately. No query settings are persisted.
    pub fn save(&self, path: &Path) -> Result<String> {
        ensure!(self.storage_bytes() <= LIMIT, "suffix model exceeds 64 MiB");
        let header = serde_json::to_string(&Header {
            version: 1,
            states: self.states,
            order: self.order,
            source: self.source.clone(),
        })?;
        let encode = |v: &[u32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>();
        let children = encode(&self.children);
        let offsets = encode(&self.offsets);
        let counts = encode(&self.counts);
        let raw: [&[u8]; 5] = [&children, &self.events, &offsets, &self.labels, &counts];
        let sha256 = digest(&header, &raw);
        let info = HashMap::from([
            ("tabrivet_suffix".to_owned(), header),
            ("sha256".to_owned(), sha256.clone()),
        ]);
        let mut views = Vec::with_capacity(FIELDS.len());
        for ((name, dtype), data) in FIELDS.into_iter().zip(raw) {
            let n = if dtype == Dtype::U32 {
                data.len() / 4
            } else {
                data.len()
            };
            views.push((name, TensorView::new(dtype, vec![n], data)?));
        }
        let bytes = tensor::serialize(views, Some(info))?;
        ensure!(
            u64::from_le_bytes(bytes[..8].try_into()?) <= HEADER,
            "oversized suffix header"
        );
        storage::atomic(path, false, |file| Ok(file.write_all(&bytes)?))?;
        Ok(sha256)
    }

    /// Load and verify a frozen model. `max_bytes` bounds its logical
    /// tables, up to 64 MiB. Decoding also needs a temporary file buffer
    /// with at most 16 KiB of metadata plus an eight-byte header length.
    pub fn load(path: &Path, max_bytes: usize) -> Result<Self> {
        Ok(Self::load_with_digest(path, max_bytes)?.0)
    }

    /// Like [`Self::load`], returning the verified content SHA-256 alongside
    /// the counts. Compare with the value returned by [`Self::save`] to
    /// identify the exact training data and tables used for a prediction.
    pub fn load_with_digest(path: &Path, max_bytes: usize) -> Result<(Self, String)> {
        let limit = max_bytes.min(LIMIT);
        let bytes = artifact::read_bounded(path, limit as u64 + HEADER + 8, HEADER)?;
        let (len, metadata) = SafeTensors::read_metadata(&bytes)?;
        ensure!(
            bytes.len() - 8 - len <= limit,
            "suffix tables exceed {limit} bytes"
        );
        let info = metadata
            .metadata()
            .as_ref()
            .context("missing suffix metadata")?;
        let header = info
            .get("tabrivet_suffix")
            .context("not a TabRivet suffix model")?;
        let h: Header = serde_json::from_str(header)?;
        ensure!(
            h.version == 1 && (2..=256).contains(&h.states) && h.order <= MAX_ORDER,
            "invalid suffix settings"
        );
        let data = SafeTensors::deserialize(&bytes)?;
        ensure!(data.len() == FIELDS.len(), "unexpected suffix tensors");
        let mut raw: [&[u8]; 5] = [&[]; 5];
        for ((name, dtype), slot) in FIELDS.into_iter().zip(&mut raw) {
            let view = data.tensor(name)?;
            ensure!(
                view.dtype() == dtype && view.shape().len() == 1,
                "invalid tensor {name}"
            );
            *slot = view.data();
        }
        let sha256 = digest(header, &raw);
        ensure!(
            info.get("sha256") == Some(&sha256),
            "suffix checksum mismatch"
        );
        let decode = |v: &[u8]| {
            v.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect()
        };
        let model = Self {
            states: h.states,
            order: h.order,
            children: decode(raw[0]),
            events: raw[1].to_vec(),
            offsets: decode(raw[2]),
            labels: raw[3].to_vec(),
            counts: decode(raw[4]),
            pool: None,
            source: h.source,
        };
        model.validate()?;
        Ok((model, sha256))
    }

    fn validate(&self) -> Result<()> {
        let n = self.contexts();
        for (offsets, ids) in [
            (&self.children, &self.events),
            (&self.offsets, &self.labels),
        ] {
            ensure!(
                offsets.len() == n + 1
                    && offsets[0] == 0
                    && offsets[n] as usize == ids.len()
                    && offsets.is_sorted(),
                "invalid suffix row offsets"
            );
            check_ids(self.states, ids)?;
            for pair in offsets.windows(2) {
                let row = &ids[pair[0] as usize..pair[1] as usize];
                ensure!(
                    row.is_sorted_by(|a, b| a < b),
                    "duplicate or unsorted suffix ID"
                );
            }
        }
        // In breadth-first order the children of nodes 0..end occupy
        // 1..children[end]+1. This also rejects cycles and detached nodes.
        let mut end = 1;
        for _ in 0..self.order {
            end = 1 + self.children[end] as usize;
        }
        ensure!(end == n, "suffix tree exceeds its declared order");
        ensure!(
            self.counts.len() == self.labels.len()
                && !self.counts.contains(&0)
                && self.offsets.windows(2).all(|p| p[0] < p[1]),
            "invalid suffix counts"
        );
        let total = self.row(0).map(|(_, n)| u64::from(n)).sum::<u64>();
        ensure!(total <= u64::from(u32::MAX), "suffix count overflow");
        if let Some(source) = &self.source {
            source.validate(self.states, self.order, total)?;
        }
        // Every observation at a child was counted once at its parent.
        // Short histories may leave mass at the parent only.
        let mut remaining = [0u32; 256];
        for i in 0..n {
            for (class, count) in self.row(i) {
                remaining[class] = count;
            }
            for edge in self.children[i]..self.children[i + 1] {
                for (class, count) in self.row(edge as usize + 1) {
                    remaining[class] = remaining[class]
                        .checked_sub(count)
                        .context("suffix children exceed parent counts")?;
                }
            }
            for (class, _) in self.row(i) {
                remaining[class] = 0;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::SuffixBuilder;

    #[test]
    fn portable_frozen_counts_preserve_budget_queries_and_checksum() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for order in [0, 3] {
            let path = dir.path().join(format!("order-{order}.safetensors"));
            let mut train = SuffixBuilder::new(3, order, 512)?;
            for (h, y) in [(&[][..], 2), (&[1, 0], 1), (&[0], 2), (&[2, 1, 0], 0)] {
                train.observe(h, y)?;
            }
            let model = train.finish()?;
            let sha = model.save(&path)?;
            assert!(model.save(&path).is_err());
            let n = model.storage_bytes();
            assert!(SuffixModel::load(&path, n - 1).is_err());
            let (loaded, verified) = SuffixModel::load_with_digest(&path, n)?;
            assert_eq!(verified, sha);
            assert_eq!(loaded.storage_bytes(), n);
            assert_eq!(
                model.probabilities(&[2, 1, 0], 3)?,
                loaded.probabilities(&[2, 1, 0], 3)?
            );
            assert_eq!(loaded.save(&path.with_extension("copy"))?, sha);
            let mut data = std::fs::read(&path)?;
            *data.last_mut().unwrap() ^= 1;
            std::fs::write(&path, data)?;
            assert!(
                SuffixModel::load(&path, n)
                    .unwrap_err()
                    .to_string()
                    .contains("checksum")
            );
        }
        Ok(())
    }

    #[test]
    fn rechecks_topology_and_parent_mass_even_with_a_valid_hash() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut train = SuffixBuilder::new(2, 1, 512)?;
        train.observe(&[1], 1)?;
        train.observe(&[0], 1)?;
        let good = train.finish()?;
        for i in 0..6 {
            let mut bad = good.clone();
            match i {
                0 => bad.children[1] = 0, // detached nodes
                1 => bad.events[1] = 0,   // duplicate child
                2 => bad.labels[1] = 2,   // out of range
                3 => bad.offsets[1] = u32::MAX,
                4 => bad.counts[0] = 1, // less than children together
                _ => bad.counts.truncate(2),
            }
            let path = dir.path().join(format!("{i}.safetensors"));
            bad.save(&path)?;
            assert!(SuffixModel::load(&path, 512).is_err());
        }
        Ok(())
    }
}
