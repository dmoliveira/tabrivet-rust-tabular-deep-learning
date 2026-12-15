//! Extract raw event IDs before one-hot encoding, keeping histories and
//! optional neural inputs in lockstep in a single bounded CSV pass.
use super::{Batch, Dataset, Profile, Record, Rows, Schema};
use crate::features::{MAX_ORDER, SuffixBuilder};
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(crate) struct Events {
    ids: [u8; MAX_ORDER],
    width: usize,
}

impl AsRef<[u8]> for Events {
    fn as_ref(&self) -> &[u8] {
        &self.ids[..self.width]
    }
}

fn events(row: &Record<'_>, schema: &Schema, number: u64) -> Result<Events> {
    let mut ids = [0; MAX_ORDER];
    let states = schema.classes.unwrap_or(2);
    for (i, text) in row.categories().enumerate() {
        // Different strings must not alias in the counts but select
        // different one-hot channels in the classifier.
        ids[i] = text
            .parse::<u8>()
            .ok()
            .filter(|&value| {
                usize::from(value) < states
                    && !text.starts_with('+')
                    && (text.len() == 1 || !text.starts_with('0'))
            })
            .with_context(|| {
                format!(
                    "data row {number}: expected a decimal ID 0..{} in {}",
                    states - 1,
                    schema.categorical[i]
                )
            })?;
    }
    Ok(Events {
        ids,
        width: schema.categorical.len(),
    })
}

pub(crate) fn fit(input: &Path, schema: &Schema, builder: &mut SuffixBuilder) -> Result<Dataset> {
    let mut rows = Rows::scan(input, schema)?;
    let mut number = 0;
    while let Some(row) = rows.next()? {
        number += 1;
        let history = events(&row, schema, number)?;
        builder.observe(history.as_ref(), row.label as u8)?;
    }
    rows.dataset()
}

pub(crate) fn batches(
    input: &Path,
    schema: &Schema,
    profile: Option<&Profile>,
    size: usize,
    mut emit: impl FnMut(&[Events], &Batch) -> Result<()>,
) -> Result<u64> {
    let mut rows = Rows::create(input, schema, false, false, None)?;
    let mut batch = Batch::default();
    let mut histories = Vec::with_capacity(size);
    let mut number = 0;
    while let Some(row) = rows.next()? {
        number += 1;
        histories.push(events(&row, schema, number)?);
        if let Some(p) = profile {
            batch.append_record(p, &row)?;
        }
        if histories.len() == size {
            emit(&histories, &batch)?;
            histories.clear();
            batch.clear();
        }
    }
    if !histories.is_empty() {
        emit(&histories, &batch)?;
    }
    ensure!(number > 0, "CSV contains no data rows");
    Ok(number)
}
