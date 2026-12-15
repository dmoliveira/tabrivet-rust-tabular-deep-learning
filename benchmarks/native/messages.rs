//! Shared one-message input and output boundaries. The timed worker never
//! links the instrumented allocator used by the separate allocation probe.
use anyhow::{Context, Result, ensure};
use clap::Args;
use std::{hint::black_box, path::PathBuf};
use tabrivet::text::{Predictor, Session};

#[derive(Args)]
pub struct Input {
    pub model: PathBuf,
    csv: PathBuf,
    column: String,
}

impl Input {
    pub fn messages(&self) -> Result<Vec<String>> {
        ensure!(self.csv.metadata()?.len() <= 16 << 20, "input too large");
        let mut r = csv::Reader::from_path(&self.csv)?;
        let index = r
            .headers()?
            .iter()
            .position(|c| c == self.column)
            .context("missing text column")?;
        let mut docs = vec![];
        for row in r.records() {
            ensure!(docs.len() < 100_000, "too many messages");
            docs.push(row?[index].to_owned());
        }
        ensure!(!docs.is_empty(), "no messages");
        Ok(docs)
    }
}

// Monomorphize both loops. The callback borrows the same output type;
// the owned result is freed before the call returns.
pub trait Reader {
    fn read<T>(&mut self, text: &str, use_row: impl FnOnce(&[f32]) -> T) -> Result<T>;
}

impl Reader for &Predictor {
    fn read<T>(&mut self, text: &str, use_row: impl FnOnce(&[f32]) -> T) -> Result<T> {
        Ok(use_row(&self.predict_one(black_box(text))?))
    }
}

impl Reader for Session<'_> {
    fn read<T>(&mut self, text: &str, use_row: impl FnOnce(&[f32]) -> T) -> Result<T> {
        Ok(use_row(self.predict_one(black_box(text))?))
    }
}
