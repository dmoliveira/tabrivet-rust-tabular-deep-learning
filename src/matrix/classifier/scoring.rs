//! A row of presence indicators and a weighted CSR row share the exact
//! forward pass. Neither the classifier nor its callers need to own both.
use super::{Classifier, CsrMatrix, Output, Scratch, buffer, product, softmax, sum};
use crate::matrix::sparse_product::output_limit;
use anyhow::{Context, Result, ensure};

pub(crate) struct Scorer<'a> {
    model: &'a Classifier,
    output: Output,
    work: Scratch,
    out: Vec<f32>,
}

impl<'a> Scorer<'a> {
    pub(super) fn new(
        model: &'a Classifier,
        (rows, columns): (usize, usize),
        output: Output,
        max_bytes: usize,
        collect: bool,
    ) -> Result<Self> {
        ensure!(
            rows > 0 && columns == model.shape.features,
            "invalid prediction shape"
        );
        let width = model.width(output);
        let remaining = if collect {
            max_bytes
                .checked_sub(product(product(rows, width)?, size_of::<f32>())?)
                .context("output exceeds budget")?
        } else {
            max_bytes
        };
        let scratch = match output {
            Output::Probabilities => model.shape.scratch_bytes()?,
            Output::Embedding => product(width, size_of::<f64>())?,
        };
        let bytes = sum(scratch, product(width, size_of::<f32>())?)?;
        ensure!(bytes <= remaining, "stream requires {bytes} bytes");
        let work = match output {
            Output::Probabilities => Scratch::new(model.shape)?,
            Output::Embedding => Scratch {
                hidden: Vec::new(),
                output: buffer(width, 0.)?,
            },
        };
        Ok(Self {
            model,
            output,
            work,
            out: buffer(width, 0.)?,
        })
    }

    fn score(&mut self, row: impl Iterator<Item = (u32, f32)>) -> Result<&[f32]> {
        match self.output {
            Output::Probabilities => {
                self.model.forward(row, &mut self.work)?;
                softmax(&mut self.work.output, 0);
            }
            Output::Embedding => self.model.project(row, &mut self.work.output)?,
        }
        for (dst, &v) in self.out.iter_mut().zip(&self.work.output) {
            *dst = v as f32;
            ensure!(dst.is_finite(), "output exceeds f32 range");
        }
        Ok(&self.out)
    }

    pub(super) fn stream(
        &mut self,
        x: &CsrMatrix,
        mut emit: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        for i in 0..x.shape().0 {
            emit(i, self.score(x.row(i)?.iter().copied())?)?;
        }
        Ok(())
    }

    pub(crate) fn for_text(
        model: &'a Classifier,
        columns: usize,
        matrix_bytes: usize,
        output_bytes: usize,
    ) -> Result<Self> {
        // Even a document containing every term fits the text CSR budget.
        // Admit the same models as the owned single-row prediction, including
        // the second output vector in its budget, without actually storing it.
        ensure!(
            columns <= output_limit((1, columns), None, matrix_bytes)?,
            "text row exceeds budget"
        );
        Self::new(
            model,
            (1, columns),
            Output::Probabilities,
            output_bytes,
            true,
        )
    }

    /// Only for sorted, deduplicated columns produced by the frozen vocabulary.
    pub(crate) fn presence(&mut self, columns: &[u32]) -> Result<&[f32]> {
        debug_assert!(columns.windows(2).all(|w| w[0] < w[1]));
        ensure!(
            columns
                .last()
                .is_none_or(|&c| (c as usize) < self.model.shape.features),
            "text feature out of bounds"
        );
        self.score(columns.iter().map(|&c| (c, 1.)))
    }

    pub(crate) fn buffer_bytes(&self) -> usize {
        (self.work.hidden.capacity() + self.work.output.capacity()) * size_of::<f64>()
            + self.out.capacity() * size_of::<f32>()
    }
}
