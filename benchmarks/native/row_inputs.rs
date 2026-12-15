//! Identical validation requests for the two clocks and the allocation probe.
use anyhow::{Result, ensure};
use clap::{Args, ValueEnum};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    hint::black_box,
    io::{self, BufReader, Read, Write},
    path::PathBuf,
};
use tabrivet::{
    Backend, Prediction, Predictor, Task,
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

// Stream CSV verification so the entire export never contributes to peak RAM.
struct Fingerprint(Sha256);

impl Write for Fingerprint {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Input {
    pub fn load(&self) -> Result<Predictor> {
        Predictor::load(&self.dir.join("TabRivet-42/best.safetensors"), Backend::Cpu)
    }

    pub fn requests(&self, model: &Predictor) -> Result<Vec<Request>> {
        let p = model.profile();
        ensure!(
            p.model.width == 32
                && matches!(p.schema.task, Task::Binary | Task::Regression)
                && (1..=68).contains(&p.inputs())
                && matches!(self.batch, 1 | 64)
        );
        let file = File::open(self.dir.join("input.f32"))?;
        let stride = 4 * p.inputs();
        let bytes = usize::try_from(file.metadata()?.len())?;
        let rows = bytes / stride;
        ensure!(rows * stride == bytes && (1..=8238).contains(&rows));
        let mut reader = BufReader::new(file);
        let mut buf = vec![0; self.batch * stride];
        let mut queries = Vec::with_capacity(rows.div_ceil(self.batch));
        for i in (0..rows).step_by(self.batch) {
            let chunk = &mut buf[..self.batch.min(rows - i) * stride];
            reader.read_exact(chunk)?;
            let x = DenseMatrix::from_flat(
                p.inputs(),
                chunk
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect(),
            )?;
            queries.push(match self.format {
                Format::Dense => Request::Dense(x),
                Format::Csr => Request::Csr(x.to_sparse(64 << 20)?),
                Format::Embeddings => Request::Embeddings(model.embed_transformed(&x)?),
            });
        }
        ensure!(reader.read(&mut [0])? == 0, "trailing validation rows");
        Ok(queries)
    }

    /// Recreate the reference CSV byte for byte in each process, before timing.
    pub fn verify<'a>(&self, model: &'a Predictor, queries: &[Request]) -> Result<Output<'a>> {
        let mut out = csv::Writer::from_writer(Fingerprint(Sha256::new()));
        if model.profile().schema.task == Task::Binary {
            out.write_record(["prediction", "probability_0", "probability_1"])?;
        } else {
            out.write_record(["prediction"])?;
        }
        let mut rows = 0;
        for query in queries {
            for reply in query.predict(model)? {
                match reply {
                    Prediction::Regression { prediction } => out.serialize((prediction,))?,
                    Prediction::Classification {
                        prediction,
                        probabilities,
                    } => {
                        out.serialize((prediction, probabilities))?;
                    }
                    Prediction::Ranking { .. } => anyhow::bail!("expected row predictions"),
                }
                rows += 1;
            }
        }
        Ok(Output {
            format: self.format,
            batch: self.batch,
            rows,
            content_sha256: model.content_sha256(),
            csv_sha256: hex::encode(out.into_inner().map_err(|e| e.into_error())?.0.finalize()),
        })
    }
}
