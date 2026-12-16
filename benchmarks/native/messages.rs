//! Shared one-message input and output boundaries. The timed worker never
//! links the instrumented allocator used by the separate allocation probe.
use anyhow::{Context, Result, ensure};
use clap::Args;
use std::{hint::black_box, path::PathBuf};
use tabrivet::text::{Predictor, Session};

#[derive(Args)]
pub struct Input {
    pub model: PathBuf,
    pub csv: PathBuf,
    pub column: String,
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

pub enum Part {
    Probabilities,
    Embedding,
}

// Monomorphize each loop. Even when the two slices cannot be borrowed
// simultaneously, both sides consume them in the same order without copies.
pub trait Reader {
    fn read(&mut self, text: &str, emit: impl FnMut(Part, &[f32]) -> Result<()>) -> Result<()>;
}

impl Reader for &Predictor {
    fn read(&mut self, text: &str, mut emit: impl FnMut(Part, &[f32]) -> Result<()>) -> Result<()> {
        emit(Part::Probabilities, &self.predict_one(black_box(text))?)
    }
}

impl Reader for Session<'_> {
    fn read(&mut self, text: &str, mut emit: impl FnMut(Part, &[f32]) -> Result<()>) -> Result<()> {
        emit(Part::Probabilities, self.predict_one(black_box(text))?)
    }
}

pub struct Pair<'a, 'm, const TOGETHER: bool>(pub &'a mut Session<'m>);

impl<const TOGETHER: bool> Reader for Pair<'_, '_, TOGETHER> {
    fn read(&mut self, text: &str, mut emit: impl FnMut(Part, &[f32]) -> Result<()>) -> Result<()> {
        let text = black_box(text);
        if TOGETHER {
            let row = self.0.predict_with_embedding(text)?;
            emit(Part::Probabilities, row.probabilities)?;
            emit(Part::Embedding, row.embedding)
        } else {
            emit(Part::Probabilities, self.0.predict_one(text)?)?;
            emit(Part::Embedding, self.0.embed_one(text)?)
        }
    }
}
