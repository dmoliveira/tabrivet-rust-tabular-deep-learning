//! Intern unsorted reporting keys once. Batch positions hold two-byte
//! IDs, independent of the model's inputs and ranking query boundaries.
use super::{Batch, Dataset, Decoder, Profile, Rows, csv::Fields};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};

pub(crate) struct GroupIndex {
    names: HashMap<String, u16>,
    limit: usize,
}

impl GroupIndex {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            names: HashMap::new(),
            limit,
        }
    }

    pub(crate) fn intern(&mut self, name: &str) -> Result<u16> {
        ensure!(
            !name.is_empty() && name.len() <= 256,
            "expected a group ID of 1–256 bytes"
        );
        if let Some(&id) = self.names.get(name) {
            return Ok(id);
        }
        ensure!(
            name.trim() == name && !name.contains(char::is_control),
            "group ID must be trimmed and free of control characters"
        );
        ensure!(
            self.names.len() < self.limit,
            "too many groups: limit is {} for this report",
            self.limit
        );
        // Reserve zero for the pooled stream.
        let id = u16::try_from(self.names.len() + 1)?;
        self.names.insert(name.to_owned(), id);
        Ok(id)
    }

    pub(crate) fn names(self) -> impl Iterator<Item = (String, u16)> {
        self.names.into_iter()
    }
}

pub(crate) struct GroupBatch<'a> {
    column: usize,
    index: &'a mut GroupIndex,
    pub ids: Vec<u16>,
}

impl<'a> GroupBatch<'a> {
    pub(crate) fn new(
        columns: &HashMap<String, usize>,
        name: &str,
        index: &'a mut GroupIndex,
    ) -> Result<Self> {
        Ok(Self {
            column: *columns.get(name).context("missing CSV group column")?,
            index,
            ids: Vec::new(),
        })
    }

    pub(crate) fn push(&mut self, fields: Fields<'_>) -> Result<()> {
        self.ids
            .push(self.index.intern(fields.raw_field(self.column))?);
        Ok(())
    }
}

pub(crate) fn grouped_batches(
    input: &Path,
    profile: &Profile,
    size: usize,
    column: &str,
    index: &mut GroupIndex,
    hash: bool,
    mut emit: impl FnMut(&Batch, &[u16]) -> Result<()>,
) -> Result<Option<Dataset>> {
    profile.validate_batch(size)?;
    ensure!(
        column != profile.schema.target,
        "cannot group by the target column"
    );
    // Check raw quoting for the group ID even when the caller has no
    // calibration split to compare against and needs no fingerprint.
    let csv = Decoder::open_strict(input, hash)?;
    let mut groups = GroupBatch::new(&csv.1, column, index)?;
    let mut rows = Rows::from_csv(csv, &profile.schema, true, None, None)?;
    let mut batch = Batch::default();
    let mut number = 0_u64;
    while let Some(row) = rows.next()? {
        number += 1;
        groups
            .push(row.fields)
            .with_context(|| format!("data row {number}"))?;
        batch.append_record(profile, &row)?;
        if groups.ids.len() == size {
            emit(&batch, &groups.ids)?;
            batch.clear();
            groups.ids.clear();
        }
    }
    if !groups.ids.is_empty() {
        emit(&batch, &groups.ids)?;
    }
    ensure!(number > 0, "CSV contains no data rows");
    hash.then(|| rows.dataset()).transpose()
}
