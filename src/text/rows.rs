//! Streaming text CSV input. Only a clean EOF commits the dataset fingerprint.
use crate::data::{Dataset, Decoder};
use crate::features::VocabularyLimits;
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(super) struct Documents {
    decoder: Decoder,
    width: usize,
    text: usize,
    target: Option<(usize, Vec<String>)>,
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
) -> Result<Documents> {
    let (decoder, columns) = Decoder::open_strict(path)?;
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
        rows: 0,
        state: State::Reading,
    })
}

impl Documents {
    fn read(&mut self) -> Result<Option<(String, Option<usize>)>> {
        let Some(width) = self.decoder.read()? else {
            ensure!(self.rows > 0, "CSV has no data rows");
            return Ok(None);
        };
        ensure!(
            width == self.width,
            "expected {} columns, got {width}",
            self.width
        );
        let text = self.decoder.raw_field(self.text);
        let limit = VocabularyLimits::default().max_document_bytes;
        ensure!(text.len() <= limit, "document exceeds {limit} bytes");
        let label = if let Some((index, labels)) = &self.target {
            let value = self.decoder.raw_field(*index);
            Some(
                labels
                    .iter()
                    .position(|label| label == value)
                    .context("unknown target label")?,
            )
        } else {
            None
        };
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

impl Iterator for Documents {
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
