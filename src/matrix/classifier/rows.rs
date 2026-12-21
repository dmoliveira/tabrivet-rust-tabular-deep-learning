use super::{CsrMatrix, DenseMatrix};
use anyhow::{Result, ensure};

// Both layouts feed the same forward and backward passes. Cloning the
// iterator replays the borrowed row without a per-example allocation.
pub(super) trait Rows {
    fn shape(&self) -> (usize, usize);
    fn active(&self, index: usize) -> Result<impl Iterator<Item = (u32, f32)> + Clone>;
}

impl Rows for CsrMatrix {
    fn shape(&self) -> (usize, usize) {
        self.shape()
    }

    fn active(&self, index: usize) -> Result<impl Iterator<Item = (u32, f32)> + Clone> {
        Ok(self.row(index)?.iter().copied())
    }
}

impl Rows for DenseMatrix {
    fn shape(&self) -> (usize, usize) {
        self.shape()
    }

    fn active(&self, index: usize) -> Result<impl Iterator<Item = (u32, f32)> + Clone> {
        let row = self.row(index)?;
        ensure!(u32::try_from(row.len()).is_ok(), "classifier row too wide");
        Ok(row
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| (x != 0.).then_some((i as u32, x))))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Architecture, Classifier, Output, Shape};
    use super::*;

    #[test]
    fn dense_restoration_and_exact_stream_budget() -> Result<()> {
        let shape = Shape {
            features: 2,
            classes: 2,
            architecture: Architecture::Logistic,
        };
        let model = Classifier::from_parameters(shape, vec![0., 1., -2., 0., 1., -1.])?;
        let x = DenseMatrix::from_flat(2, vec![0., -0., -2., 1.])?;
        let logits = model.embed_dense(&x, 40)?;
        assert_eq!(logits.row(0)?, [1., -1.]);
        assert_eq!(logits.row(1)?, [-1., -3.]);
        let p = model.predict_proba_dense(&x, 40)?;
        let expected = (1. / (1. + (-2f64).exp())) as f32;
        assert_eq!(p.row(0)?[0], expected);
        assert_eq!(p.row(1)?[0], expected);
        assert!(model.predict_proba_dense(&x, 39).is_err());
        let mut emitted = 0;
        model.stream_dense(&x, Output::Embedding, 24, |index, values| {
            assert_eq!(index, emitted);
            assert_eq!(values, logits.row(index)?);
            emitted += 1;
            Ok(())
        })?;
        assert_eq!(emitted, 2);
        assert!(
            model
                .stream_dense(&x, Output::Embedding, 23, |_, _| Ok(()))
                .is_err()
        );
        let wrong = DenseMatrix::from_flat(1, vec![0.])?;
        assert!(model.embed_dense(&wrong, 40).is_err());
        Ok(())
    }
}
