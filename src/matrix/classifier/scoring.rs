//! A row of presence indicators and a weighted CSR row share the exact
//! forward pass. Neither the classifier nor its callers need to own both.
use super::{Classifier, CsrMatrix, Output, Scratch, buffer, product, softmax, sum};
use crate::matrix::sparse_product::output_limit;
use anyhow::{Context, Result, ensure};

/// Two views of the same sparse input, borrowed from the scoring workspace.
/// The classifier uses its full-precision projection for the class head,
/// independently of the rounding of the returned embedding.
#[derive(Debug, Clone, Copy)]
pub struct PredictionWithEmbedding<'a> {
    /// Softmax probabilities in saved class order.
    pub probabilities: &'a [f32],
    /// Logits before softmax for logistic regression, post-ReLU activations otherwise.
    pub embedding: &'a [f32],
}

pub(crate) struct Scorer<'a> {
    model: &'a Classifier,
    output: Output,
    work: Scratch,
    out: Vec<f32>,
    max_bytes: usize,
    // Only a caller requesting an embedding alongside probability scratch
    // needs this second output. Ordinary predictions retain their old budget.
    embedding: Vec<f32>,
}

fn narrow(values: &[f64], out: &mut [f32]) -> Result<()> {
    debug_assert_eq!(values.len(), out.len());
    for (dst, &v) in out.iter_mut().zip(values) {
        *dst = v as f32;
        ensure!(dst.is_finite(), "output exceeds f32 range");
    }
    Ok(())
}

impl Scratch {
    fn projection(&mut self) -> &mut [f64] {
        if self.hidden.is_empty() {
            &mut self.output
        } else {
            &mut self.hidden
        }
    }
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
            max_bytes,
            embedding: Vec::new(),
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
        narrow(&self.work.output, &mut self.out)?;
        Ok(&self.out)
    }

    fn prepare_embedding(&mut self) -> Result<()> {
        if self.embedding.is_empty() {
            debug_assert!(matches!(self.output, Output::Probabilities));
            let shape = self.model.shape;
            let width = shape.embedding_width();
            let outputs = product(sum(shape.classes, width)?, size_of::<f32>())?;
            let bytes = sum(shape.scratch_bytes()?, outputs)?;
            ensure!(
                bytes <= self.max_bytes,
                "paired output requires {bytes} bytes"
            );
            self.embedding = buffer(width, 0.)?;
        }
        Ok(())
    }

    fn paired(
        &mut self,
        row: impl Iterator<Item = (u32, f32)>,
    ) -> Result<PredictionWithEmbedding<'_>> {
        self.model.forward(row, &mut self.work)?;
        // Logistic regression stores the projection in the very buffer
        // that softmax overwrites. Never feed rounded values to softmax.
        narrow(self.work.projection(), &mut self.embedding)?;
        softmax(&mut self.work.output, 0);
        narrow(&self.work.output, &mut self.out)?;
        Ok(PredictionWithEmbedding {
            probabilities: &self.out,
            embedding: &self.embedding,
        })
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

    pub(crate) fn presence(&mut self, columns: &[u32]) -> Result<&[f32]> {
        self.score(indicators(columns, self.model.shape.features)?)
    }

    pub(crate) fn embed_presence(&mut self, columns: &[u32]) -> Result<&[f32]> {
        let row = indicators(columns, self.model.shape.features)?;
        self.prepare_embedding()?;
        let projection = self.work.projection();
        self.model.project(row, projection)?;
        narrow(projection, &mut self.embedding)?;
        Ok(&self.embedding)
    }

    pub(crate) fn paired_presence(
        &mut self,
        columns: &[u32],
    ) -> Result<PredictionWithEmbedding<'_>> {
        let row = indicators(columns, self.model.shape.features)?;
        self.prepare_embedding()?;
        self.paired(row)
    }

    pub(crate) fn buffer_bytes(&self) -> usize {
        (self.work.hidden.capacity() + self.work.output.capacity()) * size_of::<f64>()
            + (self.out.capacity() + self.embedding.capacity()) * size_of::<f32>()
    }
}

/// Only for sorted, deduplicated columns produced by the frozen vocabulary.
fn indicators(columns: &[u32], width: usize) -> Result<impl Iterator<Item = (u32, f32)> + '_> {
    debug_assert!(columns.windows(2).all(|w| w[0] < w[1]));
    ensure!(
        columns.last().is_none_or(|&c| (c as usize) < width),
        "text feature out of bounds"
    );
    Ok(columns.iter().map(|&c| (c, 1.)))
}

impl Classifier {
    /// Stream both outputs in input order with one projection per CSR row.
    /// The callback receives a zero-based row index and two borrowed slices.
    /// An error stops the stream before visiting any further rows.
    ///
    /// `max_bytes` covers one row of `f64` scratch and both `f32` output
    /// slices, independent of the number of input rows. To request just one
    /// output, use [`Self::stream`] with the corresponding [`Output`].
    pub fn stream_with_embeddings(
        &self,
        x: &CsrMatrix,
        max_bytes: usize,
        mut emit: impl FnMut(usize, PredictionWithEmbedding<'_>) -> Result<()>,
    ) -> Result<()> {
        let mut scorer = Scorer::new(self, x.shape(), Output::Probabilities, max_bytes, false)?;
        scorer.prepare_embedding()?;
        for i in 0..x.shape().0 {
            emit(i, scorer.paired(x.row(i)?.iter().copied())?)?;
        }
        Ok(())
    }
}
