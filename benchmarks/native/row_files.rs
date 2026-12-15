//! Shared by the single-network and ensemble validation workers. Convert
//! inputs and hash the complete output outside the measured request loop.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader, Read, Write},
    path::Path,
};
use tabrivet::{Prediction, Task, data::Profile, matrix::DenseMatrix};

pub fn check(p: &Profile, batch: usize) -> Result<()> {
    ensure!(
        p.model.width == 32
            && matches!(p.schema.task, Task::Binary | Task::Regression)
            && (1..=68).contains(&p.inputs())
            && matches!(batch, 1 | 64)
    );
    Ok(())
}

pub fn dense<T>(
    dir: &Path,
    width: usize,
    batch: usize,
    mut request: impl FnMut(DenseMatrix) -> Result<T>,
) -> Result<Vec<T>> {
    let file = File::open(dir.join("input.f32"))?;
    let stride = 4 * width;
    let bytes = usize::try_from(file.metadata()?.len())?;
    let rows = bytes / stride;
    ensure!(rows * stride == bytes && (1..=8238).contains(&rows));
    let mut reader = BufReader::new(file);
    let mut buf = vec![0; batch * stride];
    let mut queries = Vec::with_capacity(rows.div_ceil(batch));
    for i in (0..rows).step_by(batch) {
        let chunk = &mut buf[..batch.min(rows - i) * stride];
        reader.read_exact(chunk)?;
        let x = DenseMatrix::from_flat(
            width,
            chunk
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
        )?;
        queries.push(request(x)?);
    }
    ensure!(reader.read(&mut [0])? == 0, "trailing validation rows");
    Ok(queries)
}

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

pub fn verify(
    task: Task,
    predictions: impl Iterator<Item = Result<Vec<Prediction>>>,
) -> Result<(usize, String)> {
    let mut out = csv::Writer::from_writer(Fingerprint(Sha256::new()));
    if task == Task::Binary {
        out.write_record(["prediction", "probability_0", "probability_1"])?;
    } else {
        out.write_record(["prediction"])?;
    }
    let mut rows = 0;
    for batch in predictions {
        for reply in batch? {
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
    let hash = out.into_inner().map_err(|e| e.into_error())?.0.finalize();
    Ok((rows, hex::encode(hash)))
}
