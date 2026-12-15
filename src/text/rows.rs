//! Streaming text CSV input. Only a clean EOF commits the dataset fingerprint.
use crate::data::{Dataset, Decoder, GroupBatch, GroupIndex};
use crate::features::VocabularyLimits;
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(super) struct Documents<'a> {
    decoder: Decoder,
    width: usize,
    text: usize,
    target: Option<(usize, Vec<String>)>,
    pub groups: Option<GroupBatch<'a>>,
    rows: u64,
    state: State,
}

enum State {
    Reading,
    Failed,
    Complete,
}

pub(super) fn open(
    path: &Path,
    text: &str,
    target: Option<(&str, &[String])>,
) -> Result<Documents<'static>> {
    open_with_groups(path, text, target, None)
}

pub(super) fn open_with_groups<'a>(
    path: &Path,
    text: &str,
    target: Option<(&str, &[String])>,
    group: Option<(&str, &'a mut GroupIndex)>,
) -> Result<Documents<'a>> {
    let (decoder, columns) = Decoder::open_strict(path, true)?;
    let groups = if let Some((name, index)) = group {
        ensure!(
            name != text && target.is_none_or(|(label, _)| label != name),
            "group, text and target must be different columns"
        );
        Some(GroupBatch::new(&columns, name, index)?)
    } else {
        None
    };
    let target = if let Some((name, labels)) = target {
        ensure!(name != text, "text and target must be different columns");
        let index = *columns.get(name).context("missing CSV target column")?;
        Some((index, labels.to_vec()))
    } else {
        None
    };
    Ok(Documents {
        decoder,
        width: columns.len(),
        text: *columns.get(text).context("missing CSV text column")?,
        target,
        groups,
        rows: 0,
        state: State::Reading,
    })
}

impl Documents<'_> {
    fn read(&mut self) -> Result<Option<(String, Option<usize>)>> {
        let Some(fields) = self.decoder.read()? else {
            ensure!(self.rows > 0, "CSV has no data rows");
            return Ok(None);
        };
        ensure!(
            fields.len() == self.width,
            "expected {} columns, got {}",
            self.width,
            fields.len()
        );
        let text = fields.raw_field(self.text);
        let limit = VocabularyLimits::default().max_document_bytes;
        ensure!(text.len() <= limit, "document exceeds {limit} bytes");
        let label = if let Some((index, labels)) = &self.target {
            let value = fields.raw_field(*index);
            Some(
                labels
                    .iter()
                    .position(|label| label == value)
                    .context("unknown target label")?,
            )
        } else {
            None
        };
        if let Some(groups) = &mut self.groups {
            groups.push(fields)?;
        }
        Ok(Some((text.to_owned(), label)))
    }

    pub(super) fn finish(self) -> Result<Dataset> {
        ensure!(
            matches!(self.state, State::Complete),
            "CSV scan did not complete successfully"
        );
        Ok(Dataset {
            rows: self.rows,
            groups: None,
            sha256: self.decoder.into_sha256()?,
        })
    }
}

impl Iterator for Documents<'_> {
    type Item = Result<(String, Option<usize>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if !matches!(self.state, State::Reading) {
            return None;
        }
        match self.read() {
            Ok(Some(document)) => {
                self.rows += 1;
                Some(Ok(document))
            }
            Ok(None) => {
                self.state = State::Complete;
                None
            }
            Err(error) => {
                self.state = State::Failed;
                Some(Err(error.context(format!("data row {}", self.rows + 1))))
            }
        }
    }
}

#[cfg(test)]
mod tests;
