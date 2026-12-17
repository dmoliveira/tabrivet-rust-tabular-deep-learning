//! Convert once before reserving the same caller-facing session type.
use super::inputs::BUDGET;
use anyhow::Result;
use clap::ValueEnum;
use tabrivet::ranking::{InvertedCosineIndex, SparseCosineIndex, SparseCosineSession};

#[derive(Clone, Copy, ValueEnum)]
pub enum Mode {
    Rows,
    Postings,
}

pub enum Index {
    Rows(SparseCosineIndex),
    Postings(InvertedCosineIndex),
}

impl Index {
    pub fn new(rows: SparseCosineIndex, mode: Mode) -> Result<Self> {
        Ok(match mode {
            Mode::Rows => Self::Rows(rows),
            Mode::Postings => Self::Postings(rows.into_inverted(BUDGET)?),
        })
    }

    pub fn storage_bytes(&self) -> usize {
        match self {
            Self::Rows(rows) => rows.storage_bytes(),
            Self::Postings(words) => words.storage_bytes(),
        }
    }

    pub fn session(&self, k: usize) -> Result<SparseCosineSession<'_>> {
        match self {
            Self::Rows(rows) => rows.session(k, BUDGET),
            Self::Postings(words) => words.session(k, BUDGET),
        }
    }
}
