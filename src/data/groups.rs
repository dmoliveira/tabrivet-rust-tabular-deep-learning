//! Intern unsorted reporting keys once. Batch positions hold two-byte
//! IDs, independent of the model's inputs and ranking query boundaries.
use super::{Batch, Dataset, Profile, column_batches, csv::Fields};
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
    emit: impl FnMut(&Batch, &[u16]) -> Result<()>,
) -> Result<Option<Dataset>> {
    ensure!(
        column != profile.schema.target,
        "cannot group by the target column"
    );
    column_batches(
        input,
        profile,
        size,
        ("group", column),
        hash,
        |number, value| {
            index
                .intern(value)
                .with_context(|| format!("data row {number}"))
        },
        emit,
    )
}
