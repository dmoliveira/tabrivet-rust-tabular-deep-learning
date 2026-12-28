//! Project flat Parquet shards in manifest order. Requires the `parquet`
//! feature. Use a `*.parquet.toml` manifest as `data.train` or
//! `data.validation`, or read the same records with [`Projection`].
//!
//! ```toml
//! columns = ["row_id", "x", "site", "label"]
//! shards = ["part-0.parquet", "part-1.parquet"]
//! ```
//!
//! Projection fetches footers and the selected column chunks only. Training
//! inspection and resume additionally fingerprint complete immutable files.
//! As with CSV, do not modify inputs while they are in use.
mod columns;
mod shard;

use self::{columns::Group, shard::Shard};
use crate::{Schema, config};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

const MAX_COLUMNS: usize = 256;
const BATCH: usize = 256;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    columns: Vec<String>,
    shards: Vec<PathBuf>,
}

impl Plan {
    fn open(path: &Path) -> Result<Self> {
        ensure!(
            super::parquet_manifest(path),
            "expected a .parquet.toml manifest"
        );
        let (mut plan, base) = config::read_recipe::<Self>(path)?;
        ensure!(
            (1..=MAX_COLUMNS).contains(&plan.columns.len()),
            "expected 1..={MAX_COLUMNS} projected columns"
        );
        ensure!(
            (1..=usize::from(u16::MAX)).contains(&plan.shards.len()),
            "expected 1..=65535 Parquet shards"
        );
        let mut names = BTreeSet::new();
        for name in &plan.columns {
            Schema::validate_name(name)?;
            ensure!(names.insert(name), "duplicate projection column {name}");
        }
        let mut seen = BTreeSet::new();
        for shard in &mut plan.shards {
            *shard = config::resolve_csv(&base, shard)?;
            ensure!(seen.insert(shard.clone()), "repeated Parquet shard");
        }
        Ok(plan)
    }

    // Use ordered, fixed-width content digests. Moving the same data is
    // harmless. A changed byte even in an unused column invalidates recovery.
    fn fingerprint(
        &self,
        seen: &mut BTreeSet<[u8; 32]>,
        progress: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<String> {
        let mut hash = Sha256::new();
        hash.update(b"tabrivet:parquet:1\0");
        hash.update(serde_json::to_vec(&self.columns)?);
        let mut total = 0_u64;
        let mut buffer = vec![0; 256 * 1024];
        for path in &self.shards {
            let mut file = File::open(path)?;
            let mut digest = Sha256::new();
            loop {
                let n = file.read(&mut buffer)?;
                if n == 0 {
                    break;
                }
                digest.update(&buffer[..n]);
                total = total.checked_add(n as u64).context("shard size overflow")?;
                progress(total)?;
            }
            let digest: [u8; 32] = digest.finalize().into();
            ensure!(
                seen.insert(digest),
                "duplicate Parquet shard contents within or across splits"
            );
            hash.update(digest);
        }
        Ok(hex::encode(hash.finalize()))
    }
}

#[cfg(any(feature = "train", test))]
pub(super) fn fingerprint(
    path: &Path,
    progress: &mut impl FnMut(u64) -> Result<()>,
) -> Result<String> {
    Plan::open(path)?.fingerprint(&mut BTreeSet::new(), progress)
}

/// The start of a shuffle block fits in the existing 64-bit cursor slot.
/// Zero remains the untouched-epoch sentinel. A boundary may point just
/// beyond the final row of a group, before the next footer is opened.
#[derive(Default)]
struct Position {
    shard: usize,
    group: usize,
    row: usize,
}

impl Position {
    fn pack(&self) -> u64 {
        ((self.shard as u64 + 1) << 48) | ((self.group as u64) << 32) | self.row as u64
    }
}

/// Reads one shard at a time. Only the requested columns of one row group
/// are buffered. The returned fields borrow a reusable 256-record batch.
pub struct Projection {
    plan: Plan,
    shard: Shard,
    group: Option<Group>,
    position: Position,
    batch: Vec<StringRecord>,
    index: usize,
    fetched: u64,
    failed: bool,
}

impl Projection {
    /// Open the manifest and first footer. Shard names are relative to
    /// the manifest, or use `@data/` like ordinary recipe inputs.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let plan = Plan::open(path.as_ref())?;
        let mut fetched = 0;
        let shard = Shard::open(&plan.shards[0], &plan.columns, &mut fetched)?;
        Ok(Self {
            plan,
            shard,
            group: None,
            position: Position::default(),
            batch: Vec::new(),
            index: 0,
            fetched,
            failed: false,
        })
    }

    /// Output order, independent of the physical column order.
    pub fn columns(&self) -> &[String] {
        &self.plan.columns
    }

    /// Bytes requested from the Parquet files, including headers and footers.
    /// Excludes the TOML file, filesystem read-ahead and input verification.
    pub fn bytes_fetched(&self) -> u64 {
        self.fetched
    }

    fn next_shard(&mut self) -> Result<()> {
        let next = self.position.shard + 1;
        let shard = Shard::open(
            &self.plan.shards[next],
            &self.plan.columns,
            &mut self.fetched,
        )?;
        ensure!(
            self.shard.types == shard.types,
            "projected Parquet types differ across shards"
        );
        self.shard = shard;
        self.position = Position {
            shard: next,
            ..Default::default()
        };
        Ok(())
    }

    pub(super) fn offset(&self) -> u64 {
        self.position.pack()
    }

    pub(super) fn fingerprint(&self, seen: &mut BTreeSet<[u8; 32]>) -> Result<String> {
        self.plan.fingerprint(seen, &mut |_| Ok(()))
    }

    // A fresh projection visits preceding footers only, then skips the
    // committed prefix of the requested group in each projected column.
    #[cfg(any(feature = "train", test))]
    pub(super) fn seek(&mut self, offset: u64, count: u64) -> Result<()> {
        let shard = (offset >> 48) as usize;
        let group = ((offset >> 32) & 0xffff) as usize;
        let row = offset as u32 as usize;
        ensure!(
            (1..=self.plan.shards.len()).contains(&shard),
            "invalid checkpoint shard"
        );
        let mut earlier = 0_u64;
        while self.position.shard + 1 < shard {
            earlier = earlier
                .checked_add(self.shard.rows)
                .context("shard row count overflow")?;
            self.next_shard()?;
        }
        ensure!(
            group < self.shard.groups.len() && row <= self.shard.groups[group],
            "invalid checkpoint row group or position"
        );
        for &size in &self.shard.groups[..group] {
            earlier = earlier
                .checked_add(size as u64)
                .context("row group count overflow")?;
        }
        ensure!(
            earlier.checked_add(row as u64) == Some(count),
            "Parquet cursor disagrees with committed records"
        );
        self.position.group = group;
        self.position.row = row;
        Ok(())
    }

    /// Read one record with null fields represented by empty strings.
    /// Signed numbers use decimal text, booleans use 0/1 and UTF-8 strings
    /// retain their contents. No intermediate CSV file is created. Open a
    /// fresh projection after an error; partial batches are never returned.
    pub fn read(&mut self) -> Result<Option<&StringRecord>> {
        ensure!(!self.failed, "cannot continue a failed Parquet scan");
        if self.index == self.batch.len() {
            self.failed = true;
            if self.position.row == self.shard.groups[self.position.group] {
                self.group = None;
                if self.position.group + 1 == self.shard.groups.len() {
                    if self.position.shard + 1 == self.plan.shards.len() {
                        self.failed = false;
                        return Ok(None);
                    }
                    self.next_shard()?;
                } else {
                    self.position.group += 1;
                    self.position.row = 0;
                }
            }
            let pos = &self.position;
            if self.group.is_none() {
                self.group = Some(self.shard.read_group(pos.group, &mut self.fetched)?);
            }
            let n = BATCH.min(self.shard.groups[pos.group] - pos.row);
            self.group
                .as_mut()
                .context("missing Parquet readers")?
                .fill(&mut self.batch, n, pos.row)?;
            self.failed = false;
            self.index = 0;
        }
        self.position.row += 1;
        self.index += 1;
        Ok(Some(&self.batch[self.index - 1]))
    }
}
