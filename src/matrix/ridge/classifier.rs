use super::{CsrMatrix, DenseMatrix, Ridge, dense_dot, sparse_dot, sparse_rows};
use anyhow::{Context, Result, ensure};

/// One-vs-rest ridge models with zero-based class IDs. For two classes,
/// store only class 1 and negate its margin for class 0.
///
/// ```
/// # #[cfg(feature = "train")]
/// # {
/// use tabrivet::matrix::{DenseMatrix, ridge::Config};
/// let x = DenseMatrix::from_flat(1, vec![-1., 1.])?;
/// let config = Config::new(2.);
/// let budget = config.classifier_bytes(1, 2)?;
/// let fit = config.fit_classifier(&x, &[0, 1], 2, budget)?;
/// let margins = fit.model.decision_function(&x, 32)?;
/// assert_eq!(margins, [0.5, -0.5, -0.5, 0.5]);
/// assert_eq!(fit.model.class(&margins[..2])?, 0);
/// # }
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RidgeClassifier {
    models: Vec<Ridge>,
}

impl RidgeClassifier {
    /// Restore one binary model or three or more models in class order.
    /// All components must use the same feature space.
    pub fn from_models(models: Vec<Ridge>) -> Result<Self> {
        ensure!(
            matches!(models.len(), 1 | 3..),
            "expected one binary model or one model per multiclass label"
        );
        let width = models[0].coefficients.len();
        ensure!(
            models.iter().all(|m| m.coefficients.len() == width),
            "inconsistent ridge widths"
        );
        Ok(Self { models })
    }

    /// Components in the order accepted by [`Self::from_models`].
    pub fn models(&self) -> &[Ridge] {
        &self.models
    }

    /// Number of output margins per row.
    pub fn classes(&self) -> usize {
        self.models.len().max(2)
    }

    /// Choose the largest margin in one output row. Ties, including signed
    /// zeros, go to the smallest class ID.
    pub fn class(&self, margins: &[f64]) -> Result<usize> {
        ensure!(margins.len() == self.classes(), "wrong class count");
        let mut best = 0;
        for (id, &score) in margins.iter().enumerate() {
            ensure!(score.is_finite(), "non-finite class margin");
            if score > margins[best] {
                best = id;
            }
        }
        Ok(best)
    }

    /// Row-major class margins. The output needs `8 * rows * classes` bytes.
    pub fn decision_function(&self, x: &DenseMatrix, max_bytes: usize) -> Result<Vec<f64>> {
        self.margins(x.shape(), x.rows(), dense_dot, max_bytes)
    }

    /// Score CSR rows without densifying. An empty row uses intercepts alone.
    pub fn decision_function_sparse(&self, x: &CsrMatrix, max_bytes: usize) -> Result<Vec<f64>> {
        self.margins(x.shape(), sparse_rows(x), sparse_dot, max_bytes)
    }

    fn margins<T: Copy>(
        &self,
        (rows, width): (usize, usize),
        inputs: impl Iterator<Item = T>,
        dot: impl Fn(T, &[f64]) -> f64,
        max_bytes: usize,
    ) -> Result<Vec<f64>> {
        ensure!(
            width == self.models[0].coefficients.len(),
            "ridge width mismatch"
        );
        let n = rows
            .checked_mul(self.classes())
            .context("ridge margin count overflow")?;
        ensure!(
            n <= max_bytes / size_of::<f64>(),
            "ridge margins exceed budget"
        );
        let mut values = Vec::new();
        values.try_reserve_exact(n)?;
        for row in inputs {
            for model in &self.models {
                let margin = model.intercept + dot(row, &model.coefficients);
                ensure!(margin.is_finite(), "ridge margin overflow");
                if self.models.len() == 1 {
                    values.push(-margin);
                }
                values.push(margin);
            }
        }
        Ok(values)
    }
}
