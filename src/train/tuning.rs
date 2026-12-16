//! Keep checkpoint identities portable across standalone and tuned fits.
//! Store only the two allowable digests alongside a search-owned run.
use crate::storage;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

pub(super) const FILE: &str = "tuning.json";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Generations {
    latest: String,
    previous: Option<String>,
}

pub(super) struct Binding {
    id: String,
    last: Option<String>,
}

impl Binding {
    pub(super) fn new(id: &str) -> Self {
        Self {
            id: id.to_owned(),
            last: None,
        }
    }

    fn key(&self, digest: &str) -> String {
        // Both fields have fixed width (64 hex digits).
        hex::encode(
            Sha256::new()
                .chain_update(&self.id)
                .chain_update(digest)
                .finalize(),
        )
    }

    pub(super) fn restore(path: &Path, id: &str, digest: &str) -> Result<Self> {
        let saved: Generations = storage::read_sidecar(&path.join(FILE), "tuning checkpoint")?;
        let mut binding = Self::new(id);
        let key = binding.key(digest);
        ensure!(
            key == saved.latest || saved.previous.as_ref() == Some(&key),
            "checkpoint differs from planned tuning fit"
        );
        binding.last = Some(key);
        Ok(binding)
    }

    // Called after copying the last good checkpoint to previous, but
    // before replacing latest. On either side of that rename at least
    // one generation still matches, even if the new write is interrupted.
    pub(super) fn prepare(&mut self, path: &Path, digest: &str) -> Result<()> {
        let keys = Generations {
            latest: self.key(digest),
            previous: self.last.take(),
        };
        storage::atomic(&path.join(FILE), true, |f| {
            Ok(serde_json::to_writer(f, &keys)?)
        })?;
        self.last = Some(keys.latest);
        Ok(())
    }
}
