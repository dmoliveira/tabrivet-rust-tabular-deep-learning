//! Fixed prediction headers and numeric rows only. Use `csv::Writer` for text.
use crate::{Prediction, Schema, Task};
use anyhow::{Result, ensure};
use std::io::Write;

const CAPACITY: usize = 64 * 1024;

/// One buffer per export, independent of the batch size and worker count.
/// On error, propagate immediately: dropping the writer never retries a write.
#[must_use = "finish the export before returning success from storage::atomic"]
pub(super) struct NumericWriter<W> {
    out: W,
    bytes: Vec<u8>,
    classes: usize,
    max_start: usize,
}

impl<W: Write> NumericWriter<W> {
    pub(super) fn new(out: W, schema: &Schema) -> Result<Self> {
        Self::with_prefix(out, schema, b"")
    }

    fn with_prefix(out: W, schema: &Schema, prefix: &[u8]) -> Result<Self> {
        let mut bytes = Vec::with_capacity(CAPACITY);
        bytes.extend_from_slice(prefix);
        if schema.task == Task::Ranking {
            bytes.extend_from_slice(b"score");
        } else {
            bytes.extend_from_slice(b"prediction");
        }
        let classes = if schema.task.is_classification() {
            let n = schema.classes.unwrap_or(2);
            ensure!((2..=256).contains(&n), "invalid number of classes");
            for i in 0..n {
                bytes.extend_from_slice(b",probability_");
                bytes.extend_from_slice(itoa::Buffer::new().format(i).as_bytes());
            }
            n
        } else {
            0
        };
        bytes.push(b'\n');
        // Ryū needs at most 24 bytes per f64. Allow a comma per probability,
        // three digits for class IDs 0..=255, and one final LF.
        let row_bound = if classes == 0 { 25 } else { 4 + 25 * classes };
        Ok(Self {
            out,
            bytes,
            classes,
            max_start: CAPACITY - row_bound,
        })
    }

    fn make_room(&mut self, prefix: usize) -> std::io::Result<()> {
        if self.bytes.len() + prefix > self.max_start {
            self.out.write_all(&self.bytes)?;
            self.bytes.clear();
        }
        Ok(())
    }

    pub(super) fn prediction(&mut self, value: &Prediction) -> Result<()> {
        match value {
            Prediction::Regression { prediction } | Prediction::Ranking { score: prediction } => {
                self.scalar(*prediction)
            }
            Prediction::Classification {
                prediction,
                probabilities,
            } => self.class(*prediction, probabilities),
        }
    }

    pub(super) fn scalar(&mut self, value: f64) -> Result<()> {
        ensure!(self.classes == 0, "expected class probabilities");
        self.make_room(0)?;
        self.bytes
            .extend_from_slice(ryu::Buffer::new().format(value).as_bytes());
        self.bytes.push(b'\n');
        Ok(())
    }

    pub(super) fn class(&mut self, label: usize, probabilities: &[f64]) -> Result<()> {
        ensure!(
            probabilities.len() == self.classes && label < self.classes,
            "invalid classification width or class index"
        );
        self.make_room(0)?;
        self.bytes
            .extend_from_slice(itoa::Buffer::new().format(label).as_bytes());
        // Use the same shortest decimal representation as csv's serializer.
        let mut number = ryu::Buffer::new();
        for &p in probabilities {
            self.bytes.push(b',');
            self.bytes.extend_from_slice(number.format(p).as_bytes());
        }
        self.bytes.push(b'\n');
        Ok(())
    }

    pub(super) fn finish(mut self) -> std::io::Result<()> {
        self.out.write_all(&self.bytes)?;
        self.out.flush()
    }
}

/// Same encoding as `predict`, with the original position and the index
/// of the model that scored it. Only the target scale varies across folds.
#[cfg(feature = "train")]
pub(crate) struct FoldWriter<W> {
    csv: NumericWriter<W>,
    transform: crate::TargetTransform,
    task: Task,
    probabilities: Vec<f64>,
}

#[cfg(feature = "train")]
impl<W: Write> FoldWriter<W> {
    pub fn new(out: W, schema: &Schema) -> Result<Self> {
        let csv = NumericWriter::with_prefix(out, schema, b"source_row,fold,")?;
        Ok(Self {
            probabilities: Vec::with_capacity(csv.classes),
            csv,
            task: schema.task,
            transform: schema.target_transform,
        })
    }

    pub fn push(
        &mut self,
        row: u64,
        fold: usize,
        target: crate::data::Scale,
        logits: &[f32],
    ) -> Result<()> {
        // At most 20 digits for the record, four for the fold and two commas.
        self.csv.make_room(26)?;
        let mut number = itoa::Buffer::new();
        self.csv
            .bytes
            .extend_from_slice(number.format(row).as_bytes());
        self.csv.bytes.push(b',');
        self.csv
            .bytes
            .extend_from_slice(number.format(fold).as_bytes());
        self.csv.bytes.push(b',');
        if self.task.is_classification() {
            let label = crate::metrics::softmax_into(logits, 1., &mut self.probabilities);
            self.csv.class(label, &self.probabilities)
        } else {
            self.csv.scalar(
                self.transform
                    .inverse(crate::metrics::scalar(self.task, target, logits[0]))?,
            )
        }
    }

    pub fn finish(self) -> std::io::Result<()> {
        self.csv.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_width_rows_match_csv_across_buffer_boundaries() -> Result<()> {
        for n in [2, 17, 256] {
            let mut schema = Schema::new(Task::Binary, "y", vec!["x".into()]);
            if n > 2 {
                schema.task = Task::Multiclass;
                schema.classes = Some(n);
            }
            let mut expected = csv::Writer::from_writer(Vec::new());
            expected.write_record(
                std::iter::once("prediction".to_owned())
                    .chain((0..n).map(|i| format!("probability_{i}"))),
            )?;
            let mut bytes = vec![];
            let mut actual = NumericWriter::new(&mut bytes, &schema)?;
            let mut row = vec![0.; n];
            for i in 0..(8_192 / n) {
                for (j, p) in row.iter_mut().enumerate() {
                    *p = (i * n + j) as f64 / 131_072.;
                }
                expected.serialize((n - 1, &row))?;
                actual.class(n - 1, &row)?;
            }
            actual.finish()?;
            assert!(expected.into_inner()? == bytes, "{n} classes");
        }
        Ok(())
    }

    #[test]
    fn scalar_rounding_and_write_errors() -> Result<()> {
        let schema = Schema::new(Task::Ranking, "y", vec!["x".into()]);
        let mut bytes = vec![];
        let mut actual = NumericWriter::new(&mut bytes, &schema)?;
        let mut expected = csv::Writer::from_writer(Vec::new());
        expected.write_record(["score"])?;
        for x in [
            -0.,
            0.5 + 1. / 131_072.,
            f64::from_bits(1),
            f64::MIN,
            f64::MAX,
        ] {
            expected.serialize((x,))?;
            actual.scalar(x)?;
        }
        actual.finish()?;
        assert_eq!(expected.into_inner()?, bytes);

        let mut short = [0; 7];
        let mut tail = NumericWriter::new(short.as_mut_slice(), &schema)?;
        tail.scalar(1.)?;
        assert_eq!(
            tail.finish().unwrap_err().kind(),
            std::io::ErrorKind::WriteZero
        );
        Ok(())
    }
}
