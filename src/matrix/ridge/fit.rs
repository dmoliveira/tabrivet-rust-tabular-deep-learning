//! Conjugate gradients on the centered, regularized normal equations.
//! Each operator application visits the original rows once. No stored
//! transpose, centered matrix, Gram matrix or row-sized scratch.
use super::{CsrMatrix, DenseMatrix, Ridge, RidgeClassifier, sparse_dot, sparse_rows};
use anyhow::{Context, Result, bail, ensure};

/// CPU solver settings. Prefer similarly scaled features: poorly conditioned
/// normal equations can take many iterations or fail to reach tolerance.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Positive L2 penalty on coefficients, in sum-of-squares units.
    pub alpha: f64,
    /// Required residual norm relative to its value at zero coefficients.
    pub tolerance: f64,
    /// An unconverged fit returns an error rather than a partial model.
    pub max_iterations: usize,
}

/// Final solution and convergence diagnostics.
#[derive(Debug)]
pub struct Fit {
    pub model: Ridge,
    /// Zero when the intercept alone solves the normal equations.
    pub iterations: usize,
    /// Recomputed from the input rows before returning the model.
    pub relative_residual: f64,
}

/// Convergence diagnostics follow [`RidgeClassifier::models`] order.
#[derive(Debug)]
pub struct ClassFit {
    pub model: RidgeClassifier,
    pub iterations: Vec<usize>,
    pub relative_residuals: Vec<f64>,
}

fn zeros(width: usize) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    values.try_reserve_exact(width)?;
    values.resize(width, 0.);
    Ok(values)
}

impl Config {
    /// Start with a relative residual tolerance of 1e-8 and up to 1,024 steps.
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            tolerance: 1e-8,
            max_iterations: 1024,
        }
    }

    /// Five f64 vectors: coefficients, means, residual, direction and product.
    /// This includes the returned coefficient buffer, independent of row count.
    pub fn fit_bytes(self, features: usize) -> Result<usize> {
        ensure!(features > 0, "ridge needs at least one feature");
        ensure!(
            self.alpha.is_finite() && self.alpha > 0.,
            "expected a finite positive ridge penalty"
        );
        ensure!(
            self.tolerance > 0. && self.tolerance < 1. && self.max_iterations > 0,
            "invalid ridge stopping criteria"
        );
        features
            .checked_mul(5 * size_of::<f64>())
            .context("ridge workspace size overflow")
    }

    /// Fit one continuous target per dense row, in matrix order.
    pub fn fit(self, x: &DenseMatrix, y: &[f32], max_bytes: usize) -> Result<Fit> {
        self.regression(Design::Dense(x), y, max_bytes)
    }

    /// Fit one continuous target per CSR row. Omitted entries are zeros,
    /// including when computing the intercept.
    pub fn fit_sparse(self, x: &CsrMatrix, y: &[f32], max_bytes: usize) -> Result<Fit> {
        self.regression(Design::Sparse(x), y, max_bytes)
    }

    fn regression(self, x: Design<'_>, y: &[f32], max_bytes: usize) -> Result<Fit> {
        let (rows, width) = x.shape();
        let bytes = self.fit_bytes(width)?;
        ensure!(bytes <= max_bytes, "ridge fit requires {bytes} bytes");
        ensure!(y.len() == rows && rows > 0, "ridge target count mismatch");
        ensure!(y.iter().all(|v| v.is_finite()), "non-finite ridge target");

        let mut means = zeros(width)?;
        x.means(&mut means, rows);
        self.solve(&x, &means, |i| f64::from(y[i]))
    }

    /// Fit buffers for one binary or `classes` multiclass models. Includes
    /// the returned models and diagnostics plus four shared-width vectors.
    /// No storage proportional to the number of training rows.
    pub fn classifier_bytes(self, features: usize, classes: usize) -> Result<usize> {
        ensure!(classes >= 2, "expected at least two classes");
        let models = if classes == 2 { 1 } else { classes };
        let first = self.fit_bytes(features)?;
        let per_model = size_of::<Ridge>() + size_of::<usize>() + size_of::<f64>();
        (models - 1)
            .checked_mul(features)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .and_then(|n| n.checked_add(first))
            .and_then(|n| n.checked_add(models.checked_mul(per_model)?))
            .filter(|&n| n <= isize::MAX as usize)
            .context("ridge classifier workspace size overflow")
    }

    /// Fit one-vs-rest margins from dense rows. Each class ID in
    /// `0..classes` must occur in the training labels.
    pub fn fit_classifier(
        self,
        x: &DenseMatrix,
        labels: &[usize],
        classes: usize,
        max_bytes: usize,
    ) -> Result<ClassFit> {
        self.classify(Design::Dense(x), labels, classes, max_bytes)
    }

    /// Fit the same margins directly on CSR rows, including implicit zeros.
    pub fn fit_classifier_sparse(
        self,
        x: &CsrMatrix,
        labels: &[usize],
        classes: usize,
        max_bytes: usize,
    ) -> Result<ClassFit> {
        self.classify(Design::Sparse(x), labels, classes, max_bytes)
    }

    fn classify(
        self,
        x: Design<'_>,
        labels: &[usize],
        classes: usize,
        max_bytes: usize,
    ) -> Result<ClassFit> {
        let (rows, width) = x.shape();
        let bytes = self.classifier_bytes(width, classes)?;
        ensure!(
            bytes <= max_bytes,
            "ridge classifier requires {bytes} bytes"
        );
        ensure!(
            labels.len() == rows && rows >= classes,
            "invalid label count"
        );
        ensure!(labels.iter().all(|&k| k < classes), "class ID out of range");
        let first = usize::from(classes == 2);
        let n = classes - first;
        let mut iterations = Vec::new();
        iterations.try_reserve_exact(n)?;
        iterations.resize(n, 0);
        // Reuse the diagnostics buffer for class coverage before solving.
        for &label in labels {
            if label >= first {
                iterations[label - first] += 1;
            }
        }
        ensure!(
            !iterations.contains(&0) && (first == 0 || iterations[0] < rows),
            "missing ridge training class"
        );
        let mut means = zeros(width)?;
        x.means(&mut means, rows);
        let mut models = Vec::new();
        models.try_reserve_exact(n)?;
        let mut relative_residuals = Vec::new();
        relative_residuals.try_reserve_exact(n)?;
        for (j, steps) in iterations.iter_mut().enumerate() {
            let class = j + first;
            let fit = self.solve(&x, &means, |i| if labels[i] == class { 1. } else { -1. })?;
            models.push(fit.model);
            *steps = fit.iterations;
            relative_residuals.push(fit.relative_residual);
        }
        Ok(ClassFit {
            model: RidgeClassifier::from_models(models)?,
            iterations,
            relative_residuals,
        })
    }

    fn solve(self, x: &Design<'_>, means: &[f64], target: impl Fn(usize) -> f64) -> Result<Fit> {
        let (rows, width) = x.shape();
        let average = (0..rows).map(&target).sum::<f64>() / rows as f64;
        let mut coefficients = zeros(width)?;
        let mut residual = zeros(width)?;
        let mut direction = zeros(width)?;
        let mut product = zeros(width)?;
        let recompute = |w: &[f64], out: &mut [f64]| {
            x.apply(means, w, out, |i, fitted| target(i) - average - fitted);
            add(out, w, -self.alpha);
            dot(out, out)
        };
        let initial = recompute(&coefficients, &mut residual);
        ensure!(initial.is_finite(), "ridge residual overflow");
        let mut squared = initial;
        let mut iterations = 0;
        direction.copy_from_slice(&residual);
        while squared > 0. {
            x.apply(means, &direction, &mut product, |_, projection| projection);
            add(&mut product, &direction, self.alpha);
            let curvature = dot(&direction, &product);
            ensure!(
                curvature.is_finite() && curvature > 0.,
                "invalid ridge curvature; check feature scales"
            );
            let step = squared / curvature;
            add(&mut coefficients, &direction, step);
            add(&mut residual, &product, -step);
            iterations += 1;
            let next = dot(&residual, &residual);
            ensure!(next.is_finite(), "ridge residual overflow");
            if (next / initial).sqrt() <= self.tolerance || iterations == self.max_iterations {
                // The recursive residual can drift. Restart from the true
                // gradient if rounding made the stopping test optimistic.
                squared = recompute(&coefficients, &mut residual);
                ensure!(squared.is_finite(), "ridge residual overflow");
                if (squared / initial).sqrt() <= self.tolerance {
                    break;
                }
                if iterations == self.max_iterations {
                    bail!("ridge did not converge in {iterations} iterations");
                }
                direction.copy_from_slice(&residual);
            } else {
                let beta = next / squared;
                for (p, r) in direction.iter_mut().zip(&residual) {
                    *p = r + beta * *p;
                }
                squared = next;
            }
        }
        let intercept = average - dot(means, &coefficients);
        Ok(Fit {
            model: Ridge::from_parameters(coefficients, intercept)?,
            iterations,
            relative_residual: if initial == 0. {
                0.
            } else {
                (squared / initial).sqrt()
            },
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add(a: &mut [f64], b: &[f64], scale: f64) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += scale * y;
    }
}

// Independent projections can overlap without reordering a single dot
// product. Accumulate the transpose product in the original row order too.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn apply_four(
    rows: [&[f32]; 4],
    means: &[f64],
    w: &[f64],
    out: &mut [f64],
    f: impl Fn(usize, f64) -> f64,
) {
    let width = w.len();
    let [a, b, c, d] = rows;
    assert!(a.len() == width && b.len() == width && c.len() == width && d.len() == width);
    assert!(means.len() == width && out.len() == width);
    let mut dots = [-0.; 4];
    for j in 0..width {
        let (m, weight) = (means[j], w[j]);
        dots[0] += (f64::from(a[j]) - m) * weight;
        dots[1] += (f64::from(b[j]) - m) * weight;
        dots[2] += (f64::from(c[j]) - m) * weight;
        dots[3] += (f64::from(d[j]) - m) * weight;
    }
    let values: [f64; 4] = std::array::from_fn(|i| f(i, dots[i]));
    for j in 0..width {
        let m = means[j];
        out[j] += (f64::from(a[j]) - m) * values[0];
        out[j] += (f64::from(b[j]) - m) * values[1];
        out[j] += (f64::from(c[j]) - m) * values[2];
        out[j] += (f64::from(d[j]) - m) * values[3];
    }
}

enum Design<'a> {
    Dense(&'a DenseMatrix),
    Sparse(&'a CsrMatrix),
}

impl Design<'_> {
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Dense(x) => x.shape(),
            Self::Sparse(x) => x.shape(),
        }
    }

    fn means(&self, sums: &mut [f64], rows: usize) {
        match self {
            Self::Dense(x) => {
                for row in x.rows() {
                    for (sum, &v) in sums.iter_mut().zip(row) {
                        *sum += f64::from(v);
                    }
                }
            }
            Self::Sparse(x) => {
                for &(j, v) in x.csr_parts().1 {
                    sums[j as usize] += f64::from(v);
                }
            }
        }
        for sum in sums {
            *sum /= rows as f64;
        }
    }

    /// Compute Xcᵀ f(Xc w) where Xc is the implicitly centered design.
    fn apply(&self, means: &[f64], w: &[f64], out: &mut [f64], f: impl Fn(usize, f64) -> f64) {
        out.fill(0.);
        match self {
            Self::Dense(x) => {
                let mut rows = x.rows().enumerate();
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                if w.len() >= 128 {
                    while rows.len() >= 4 {
                        let [(i, a), (_, b), (_, c), (_, d)] =
                            std::array::from_fn(|_| rows.next().unwrap());
                        apply_four([a, b, c, d], means, w, out, |k, v| f(i + k, v));
                    }
                }
                for (i, row) in &mut rows {
                    let centered = row.iter().zip(means).map(|(&v, m)| f64::from(v) - m);
                    let projected = centered.clone().zip(w).map(|(v, a)| v * a).sum();
                    let value = f(i, projected);
                    for (dst, v) in out.iter_mut().zip(centered) {
                        *dst += v * value;
                    }
                }
            }
            Self::Sparse(x) => {
                // Distribute the dense centering correction once per product,
                // not once per row. Empty rows still contribute to the sum.
                let shift = dot(means, w);
                let mut sum = 0.;
                for (i, row) in sparse_rows(x).enumerate() {
                    let value = f(i, sparse_dot(row, w) - shift);
                    for &(j, v) in row {
                        out[j as usize] += f64::from(v) * value;
                    }
                    sum += value;
                }
                add(out, means, -sum);
            }
        }
    }
}
