//! Identical validation requests for the two clocks and the allocation probe.
#[path = "row_files.rs"]
mod files;
use anyhow::Result;
use clap::{Args, ValueEnum};
use serde::Serialize;
use std::{hint::black_box, path::PathBuf};
use tabrivet::{
    Backend, Prediction, Predictor,
    matrix::{CsrMatrix, DenseMatrix},
};

#[derive(Clone, Copy, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Dense,
    Csr,
    Embeddings,
}

#[derive(Args)]
pub struct Input {
    dir: PathBuf,
    batch: usize,
    format: Format,
}

pub enum Request {
    Dense(DenseMatrix),
    Csr(CsrMatrix),
    Embeddings(DenseMatrix),
}

impl Request {
    fn predict(&self, model: &Predictor) -> Result<Vec<Prediction>> {
        match black_box(self) {
            Self::Dense(x) => model.predict_transformed(x),
            Self::Csr(x) => model.predict_sparse(x),
            Self::Embeddings(x) => model.predict_embeddings(x),
        }
    }

    pub fn consume(&self, model: &Predictor) -> Result<()> {
        drop(black_box(self.predict(model)?));
        Ok(())
    }
}

#[derive(Serialize)]
pub struct Output<'a> {
    format: Format,
    batch: usize,
    rows: usize,
    content_sha256: &'a str,
    csv_sha256: String,
}

impl Input {
    pub fn load(&self) -> Result<Predictor> {
        Predictor::load(&self.dir.join("TabRivet-42/best.safetensors"), Backend::Cpu)
    }

    pub fn requests(&self, model: &Predictor) -> Result<Vec<Request>> {
        let p = model.profile();
        files::check(p, self.batch)?;
        files::dense(&self.dir, p.inputs(), self.batch, |x| {
            Ok(match self.format {
                Format::Dense => Request::Dense(x),
                Format::Csr => Request::Csr(x.to_sparse(64 << 20)?),
                Format::Embeddings => Request::Embeddings(model.embed_transformed(&x)?),
            })
        })
    }

    /// Recreate the reference CSV byte for byte in each process, before timing.
    pub fn verify<'a>(&self, model: &'a Predictor, queries: &[Request]) -> Result<Output<'a>> {
        let (rows, csv_sha256) = files::verify(
            model.profile().schema.task,
            queries.iter().map(|q| q.predict(model)),
        )?;
        Ok(Output {
            format: self.format,
            batch: self.batch,
            rows,
            content_sha256: model.content_sha256(),
            csv_sha256,
        })
    }
}
