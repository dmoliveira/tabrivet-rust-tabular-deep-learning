//! Ridge regression and classification for dense and sparse feature matrices.
//!
//! Minimize the **sum** of squared errors plus `alpha * ||weights||²`,
//! with an unpenalized intercept. Inputs are finite f32 values in feature
//! order. The solver and predictions use f64. No implicit scaling: learn
//! any scaling on the fit split and apply it to later inputs too.
//!
//! ```
//! # #[cfg(feature = "train")]
//! # {
//! use tabrivet::matrix::{DenseMatrix, ridge::Config};
//! let x = DenseMatrix::from_flat(1, vec![1., 2., 3.])?;
//! let fit = Config::new(2.).fit(&x, &[3., 5., 7.], 1024)?;
//! let next = DenseMatrix::from_flat(1, vec![4.])?;
//! assert_eq!(fit.model.predict(&next, 8)?, [7.]);
//! # }
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! For classification, [`RidgeClassifier`] returns one margin per class,
//! not probabilities. Use the largest margin, with lower IDs winning ties.
//!
//! Fitting needs the default `train` feature. Restoring coefficients and
//! predicting also work in inference-only builds. Budgets count new numeric
//! buffers, excluding input data, spare capacity, allocator overhead and stack.
use super::{CsrMatrix, DenseMatrix};
use anyhow::{Result, ensure};

mod classifier;
pub use classifier::RidgeClassifier;
#[cfg(feature = "train")]
mod fit;
#[cfg(feature = "train")]
pub use fit::{ClassFit, Config, Fit};

/// One coefficient per input column, plus a bias. A model trained on CSR
/// can score dense inputs in the same feature order and vice versa.
#[derive(Debug, Clone, PartialEq)]
pub struct Ridge {
    coefficients: Vec<f64>,
    intercept: f64,
}

impl Ridge {
    /// Restore a model from its coefficients and unpenalized intercept.
    pub fn from_parameters(coefficients: Vec<f64>, intercept: f64) -> Result<Self> {
        ensure!(
            !coefficients.is_empty()
                && intercept.is_finite()
                && coefficients.iter().all(|v| v.is_finite()),
            "expected finite ridge parameters and at least one feature"
        );
        Ok(Self {
            coefficients,
            intercept,
        })
    }

    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    /// Score dense rows. The output requires eight bytes per row.
    pub fn predict(&self, x: &DenseMatrix, max_bytes: usize) -> Result<Vec<f64>> {
        let products = x.rows().map(|row| dense_dot(row, &self.coefficients));
        self.scores(x.shape(), max_bytes, products)
    }

    /// Score CSR rows without densifying. Empty rows return the intercept.
    pub fn predict_sparse(&self, x: &CsrMatrix, max_bytes: usize) -> Result<Vec<f64>> {
        let products = sparse_rows(x).map(|row| sparse_dot(row, &self.coefficients));
        self.scores(x.shape(), max_bytes, products)
    }

    fn scores(
        &self,
        (rows, width): (usize, usize),
        max_bytes: usize,
        products: impl Iterator<Item = f64>,
    ) -> Result<Vec<f64>> {
        ensure!(width == self.coefficients.len(), "ridge width mismatch");
        ensure!(
            rows <= max_bytes / size_of::<f64>(),
            "ridge predictions exceed budget"
        );
        let mut values = Vec::new();
        values.try_reserve_exact(rows)?;
        for product in products {
            let y = self.intercept + product;
            ensure!(y.is_finite(), "ridge prediction overflow");
            values.push(y);
        }
        Ok(values)
    }
}

fn dense_dot(row: &[f32], weights: &[f64]) -> f64 {
    row.iter()
        .zip(weights)
        .map(|(&v, w)| f64::from(v) * w)
        .sum()
}

fn sparse_rows(x: &CsrMatrix) -> impl Iterator<Item = &[(u32, f32)]> {
    let (offsets, entries) = x.csr_parts();
    offsets.windows(2).map(|span| &entries[span[0]..span[1]])
}

fn sparse_dot(row: &[(u32, f32)], weights: &[f64]) -> f64 {
    row.iter()
        .map(|&(j, v)| f64::from(v) * weights[j as usize])
        .sum()
}

#[cfg(test)]
mod tests;
