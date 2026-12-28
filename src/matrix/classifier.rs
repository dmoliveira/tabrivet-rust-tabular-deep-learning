//! Logistic regression and a one-hidden-layer classifier for dense or CSR rows.
//! Both paths visit nonzero columns in order. All-zero rows use the learned
//! biases. There is no implicit scaling.
//!
//! ```
//! # #[cfg(feature = "train")]
//! # {
//! use tabrivet::features::BinaryVocabulary;
//! use tabrivet::matrix::classifier::{Architecture, Config};
//! let train = ["green apple", "yellow pear", "pine chair", "oak table"];
//! let words = BinaryVocabulary::fit(train, 1, Default::default())?;
//! let budget = 1 << 20; // 1 MiB per call
//! let x = words.transform(train, budget)?;
//! let valid = words.transform(["apple pie", "oak chair"], budget)?;
//! let config = Config::new(Architecture::Relu { hidden: 8 }, 2);
//! let fit = config.fit((&x, &[0, 0, 1, 1]), (&valid, &[0, 1]), budget)?;
//! let new_rows = words.transform(["pear", "pine"], budget)?;
//! assert_eq!(fit.model.predict_proba(&new_rows, budget)?.shape(), (2, 2));
//! assert_eq!(fit.model.embed(&new_rows, budget)?.shape(), (2, 8));
//! # }
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! Fitting requires the default `train` feature. Loading, prediction and
//! embeddings also work with `--no-default-features`. All paths use the CPU.
//! Budgets cover new logical numeric buffers, excluding inputs, allocator
//! overhead, stack, and any memory retained by a streaming callback.
mod ablation;
mod rows;
mod scoring;
mod storage;
use super::{CsrMatrix, DenseMatrix};
pub use ablation::{AblationBudget, FeatureEffect};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "train")]
use rand::{RngExt, SeedableRng, seq::SliceRandom};
#[cfg(feature = "train")]
use rand_chacha::ChaCha8Rng;
use rows::Rows;
pub use scoring::PredictionWithEmbedding;
pub(crate) use scoring::Scorer;
pub use storage::{Inference, Inspection};

/// Both designs end with a softmax over all classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Architecture {
    /// One affine map from input columns to class logits.
    Logistic,
    /// An affine projection, positive part, then an affine class head.
    Relu { hidden: usize },
}

/// Online AdaGrad with an initial squared-gradient sum of 0.01 per weight.
/// Epochs visit every row once in a seeded random order. Weights and
/// accumulators are f32; sums, gradients and log losses use f64.
#[cfg(feature = "train")]
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub architecture: Architecture,
    /// Labels are zero-based indices in 0..classes.
    pub classes: usize,
    pub epochs: usize,
    pub learning_rate: f32,
    pub seed: u64,
    /// Effective first-layer fan-in for ReLU initialization (default 9).
    /// For sparse binary rows, use a typical number of active columns.
    pub active_inputs: usize,
}

#[cfg(feature = "train")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Epoch {
    pub epoch: usize,
    /// Mean pre-update loss along the shuffled trajectory, in nats.
    pub online_loss: f64,
    /// Mean loss of the fixed end-of-epoch model, in nats.
    pub validation_loss: f64,
}

#[cfg(feature = "train")]
#[derive(Debug)]
pub struct Fit {
    pub model: Classifier,
    pub history: Vec<Epoch>,
    /// One-based. Ordinary fits keep the earliest minimum validation loss;
    /// balanced-accuracy fits keep the earliest maximum mean recall.
    pub best_epoch: usize,
}

/// Opt-in checkpoint selection by the mean of the validation class recalls.
#[cfg(feature = "train")]
#[derive(Clone, Copy, Debug)]
pub struct BalancedAccuracy(Config);

/// The unchanged fit history and one balanced accuracy per completed epoch.
#[cfg(feature = "train")]
#[derive(Debug)]
pub struct BalancedFit {
    pub fit: Fit,
    /// Unweighted mean recall across all configured classes. Larger is better.
    /// Entries correspond to [`Fit::history`], in epoch order.
    pub validation_balanced_accuracy: Vec<f64>,
}

#[cfg(feature = "train")]
#[derive(Clone, Copy)]
enum Selection {
    Loss,
    BalancedAccuracy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub features: usize,
    pub classes: usize,
    pub architecture: Architecture,
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).context("classifier size overflow")
}

fn sum(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).context("classifier size overflow")
}

fn buffer<T: Copy>(len: usize, fill: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)?;
    v.resize(len, fill);
    Ok(v)
}

impl Shape {
    fn hidden(self) -> usize {
        match self.architecture {
            Architecture::Logistic => 0,
            Architecture::Relu { hidden } => hidden,
        }
    }

    pub fn embedding_width(self) -> usize {
        match self.architecture {
            Architecture::Logistic => self.classes,
            Architecture::Relu { hidden } => hidden,
        }
    }

    pub fn parameter_count(self) -> Result<usize> {
        ensure!(
            self.features > 0 && self.classes >= 2 && self.embedding_width() > 0,
            "expected positive features and layer widths, and at least two classes"
        );
        let first = product(sum(self.features, 1)?, self.embedding_width())?;
        match self.architecture {
            Architecture::Logistic => Ok(first),
            Architecture::Relu { hidden } => sum(first, product(sum(hidden, 1)?, self.classes)?),
        }
    }

    fn scratch_bytes(self) -> Result<usize> {
        product(sum(self.hidden(), self.classes)?, size_of::<f64>())
    }
}

#[cfg(feature = "train")]
impl Config {
    /// Fixed starting settings for thin, roughly binary bags of words.
    pub fn new(architecture: Architecture, classes: usize) -> Self {
        Self {
            architecture,
            classes,
            seed: 42,
            active_inputs: 9,
            epochs: 8,
            learning_rate: match architecture {
                Architecture::Logistic => 0.10,
                Architecture::Relu { .. } => 0.03,
            },
        }
    }

    /// Preflight weights, accumulator, best checkpoint, permutation, scratch and history.
    pub fn fit_bytes(self, rows: usize, features: usize) -> Result<usize> {
        ensure!(
            rows > 0 && self.epochs > 0,
            "expected training rows and epochs"
        );
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate > 0.,
            "invalid learning rate"
        );
        let shape = self.shape(features);
        ensure!(
            shape.hidden() == 0 || self.active_inputs > 0,
            "invalid ReLU fan-in"
        );
        let params = product(shape.parameter_count()?, 3 * size_of::<f32>())?;
        let order = product(rows, size_of::<usize>())?;
        let history = product(self.epochs, size_of::<Epoch>())?;
        sum(sum(params, order)?, sum(history, shape.scratch_bytes()?)?)
    }

    fn shape(self, features: usize) -> Shape {
        Shape {
            features,
            classes: self.classes,
            architecture: self.architecture,
        }
    }

    /// Select the checkpoint with the highest validation balanced accuracy.
    /// This does not change the training loss, row order, or random seed.
    pub fn with_balanced_accuracy(self) -> BalancedAccuracy {
        BalancedAccuracy(self)
    }

    /// Provide disjoint train and validation splits. Empty rows use biases only.
    pub fn fit(
        self,
        train: (&CsrMatrix, &[usize]),
        validation: (&CsrMatrix, &[usize]),
        max_bytes: usize,
    ) -> Result<Fit> {
        self.fit_rows(train, validation, max_bytes, Selection::Loss)
            .map(|(fit, _)| fit)
    }

    /// Fit on dense rows without constructing a sparse copy. The same
    /// [`Self::fit_bytes`] budget and validation rules apply as for CSR.
    /// For ReLU, set `active_inputs` to the typical number of nonzero inputs.
    ///
    /// ```
    /// use tabrivet::matrix::{DenseMatrix, classifier::{Architecture, Config}};
    /// let x = DenseMatrix::from_flat(2, vec![1., 0., 2., 1., -1., 0., -2., 1.])?;
    /// let valid = DenseMatrix::from_flat(2, vec![1.5, 0., -1.5, 0.])?;
    /// let config = Config::new(Architecture::Logistic, 2);
    /// let fit = config.fit_dense((&x, &[1, 1, 0, 0]), (&valid, &[1, 0]), 1024)?;
    /// let p = fit.model.predict_proba_dense(&valid, 128)?;
    /// assert!(p.row(0)?[1] > p.row(1)?[1]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn fit_dense(
        self,
        train: (&DenseMatrix, &[usize]),
        validation: (&DenseMatrix, &[usize]),
        max_bytes: usize,
    ) -> Result<Fit> {
        self.fit_rows(train, validation, max_bytes, Selection::Loss)
            .map(|(fit, _)| fit)
    }

    fn fit_rows<M: Rows>(
        self,
        train: (&M, &[usize]),
        validation: (&M, &[usize]),
        max_bytes: usize,
        selection: Selection,
    ) -> Result<(Fit, Vec<f64>)> {
        let (x, y) = train;
        let (valid, labels) = validation;
        let (rows, features) = x.shape();
        let shape = self.shape(features);
        let balanced = matches!(selection, Selection::BalancedAccuracy);
        let bytes = if balanced {
            self.with_balanced_accuracy().fit_bytes(rows, features)?
        } else {
            self.fit_bytes(rows, features)?
        };
        ensure!(bytes <= max_bytes, "fit requires {bytes} bytes");
        ensure!(valid.shape().1 == features, "validation width mismatch");
        for (matrix, targets) in [train, validation] {
            ensure!(
                !targets.is_empty() && matrix.shape().0 == targets.len(),
                "label count mismatch or empty split"
            );
            ensure!(
                targets.iter().all(|&t| t < self.classes),
                "class index out of range"
            );
        }

        let mut support = if balanced {
            buffer(self.classes, 0usize)?
        } else {
            Vec::new()
        };
        let mut hits = if balanced {
            buffer(self.classes, 0usize)?
        } else {
            Vec::new()
        };
        if balanced {
            for &label in labels {
                support[label] += 1;
            }
            if let Some(missing) = support.iter().position(|&count| count == 0) {
                anyhow::bail!("validation class {missing} has no rows");
            }
        }

        let n = shape.parameter_count()?;
        let mut model = Classifier {
            shape,
            weights: buffer(n, 0.)?,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        if let Architecture::Relu { hidden } = self.architecture {
            let head = (features + 1) * hidden;
            initialize(
                &mut model.weights[..features * hidden],
                self.active_inputs,
                &mut rng,
            );
            initialize(
                &mut model.weights[head..head + hidden * self.classes],
                hidden,
                &mut rng,
            );
        }
        // Identical shuffles for paired seeds, regardless of architecture.
        rng.set_stream(1);
        rng.set_word_pos(0);
        let mut squares = buffer(n, 0.01f32)?;
        let mut best = buffer(n, 0.)?;
        let mut best_score = if balanced {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let mut best_epoch = 0;
        let mut order = buffer(rows, 0usize)?;
        for (i, index) in order.iter_mut().enumerate() {
            *index = i;
        }
        let mut history = Vec::new();
        history.try_reserve_exact(self.epochs)?;
        let mut balanced_history = Vec::new();
        if balanced {
            balanced_history.try_reserve_exact(self.epochs)?;
        }
        let mut work = Scratch::new(shape)?;
        for epoch in 1..=self.epochs {
            order.shuffle(&mut rng);
            let mut online_loss = 0.;
            for &i in &order {
                let row = x.active(i)?;
                model.forward(row.clone(), &mut work)?;
                online_loss += loss_gradient(&mut work.output, y[i]);
                model.backward(row, &mut work, |j, w, g| {
                    let s = &mut squares[j];
                    *s = (f64::from(*s) + g * g) as f32;
                    *w = (f64::from(*w) - f64::from(self.learning_rate) * g / f64::from(*s).sqrt())
                        as f32;
                    ensure!(s.is_finite() && w.is_finite(), "AdaGrad overflow");
                    Ok(())
                })?;
            }
            let mut validation_loss = 0.;
            hits.fill(0);
            for (i, &label) in labels.iter().enumerate() {
                model.forward(valid.active(i)?, &mut work)?;
                validation_loss += softmax(&mut work.output, label);
                if balanced
                    && first_max(work.output.iter().map(|&probability| probability as f32)) == label
                {
                    hits[label] += 1;
                }
            }
            online_loss /= rows as f64;
            validation_loss /= labels.len() as f64;
            history.push(Epoch {
                epoch,
                online_loss,
                validation_loss,
            });
            let score = if balanced {
                let score = hits
                    .iter()
                    .zip(&support)
                    .map(|(&correct, &total)| correct as f64 / total as f64)
                    .sum::<f64>()
                    / self.classes as f64;
                balanced_history.push(score);
                score
            } else {
                validation_loss
            };
            let improved = if balanced {
                score > best_score
            } else {
                score < best_score
            };
            if improved {
                best_score = score;
                best_epoch = epoch;
                best.copy_from_slice(&model.weights);
            }
        }
        model.weights = best;
        Ok((
            Fit {
                model,
                history,
                best_epoch,
            },
            balanced_history,
        ))
    }
}

#[cfg(feature = "train")]
impl BalancedAccuracy {
    /// Include the original training buffers, two class-count arrays and
    /// one additional `f64` history value per epoch.
    pub fn fit_bytes(self, rows: usize, features: usize) -> Result<usize> {
        let counts = product(self.0.classes, 2 * size_of::<usize>())?;
        let history = product(self.0.epochs, size_of::<f64>())?;
        sum(self.0.fit_bytes(rows, features)?, sum(counts, history)?)
    }

    /// Fit CSR rows and restore the earliest epoch with the largest mean
    /// recall. Every configured class must occur in the full validation
    /// split. Class ties use the smallest ID after rounding the predicted
    /// probabilities to `f32`, as in [`Classifier::class`].
    pub fn fit(
        self,
        train: (&CsrMatrix, &[usize]),
        validation: (&CsrMatrix, &[usize]),
        max_bytes: usize,
    ) -> Result<BalancedFit> {
        let (fit, validation_balanced_accuracy) =
            self.0
                .fit_rows(train, validation, max_bytes, Selection::BalancedAccuracy)?;
        Ok(BalancedFit {
            fit,
            validation_balanced_accuracy,
        })
    }

    /// Fit dense rows using the same budget and selection as [`Self::fit`].
    pub fn fit_dense(
        self,
        train: (&DenseMatrix, &[usize]),
        validation: (&DenseMatrix, &[usize]),
        max_bytes: usize,
    ) -> Result<BalancedFit> {
        let (fit, validation_balanced_accuracy) =
            self.0
                .fit_rows(train, validation, max_bytes, Selection::BalancedAccuracy)?;
        Ok(BalancedFit {
            fit,
            validation_balanced_accuracy,
        })
    }
}

#[cfg(feature = "train")]
fn initialize(weights: &mut [f32], fan_in: usize, rng: &mut ChaCha8Rng) {
    let bound = (6. / fan_in as f32).sqrt();
    for w in weights {
        *w = (2. * rng.random::<f32>() - 1.) * bound;
    }
}

struct Scratch {
    hidden: Vec<f64>,
    output: Vec<f64>,
}

impl Scratch {
    fn new(shape: Shape) -> Result<Self> {
        Ok(Self {
            hidden: buffer(shape.hidden(), 0.)?,
            output: buffer(shape.classes, 0.)?,
        })
    }
}

/// Replace logits with probabilities. Keep the loss in shifted coordinates
/// even when adding log(sum) to the largest logit would round it away.
fn softmax(scores: &mut [f64], target: usize) -> f64 {
    let mut peak = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[peak] {
            peak = i;
        }
    }
    let max = scores[peak];
    let gap = max - scores[target];
    scores[peak] = f64::NEG_INFINITY;
    let mut tail = 0.;
    for s in &mut *scores {
        *s = (*s - max).exp();
        tail += *s;
    }
    scores[peak] = 1.;
    for s in scores {
        *s /= 1. + tail;
    }
    gap + tail.ln_1p()
}

fn first_max(mut scores: impl Iterator<Item = f32>) -> usize {
    let mut best = 0;
    let mut value = scores.next().expect("classifier has at least two classes");
    for (i, candidate) in scores.enumerate() {
        if candidate > value {
            best = i + 1;
            value = candidate;
        }
    }
    best
}

#[cfg(feature = "train")]
fn loss_gradient(scores: &mut [f64], target: usize) -> f64 {
    let loss = softmax(scores, target);
    scores[target] -= 1.;
    if scores[target] == 0. {
        // Preserve the small negative residual when p_y rounded to one.
        scores[target] = -scores.iter().sum::<f64>();
    }
    loss
}

#[derive(Clone, Copy, Debug)]
pub enum Output {
    Probabilities,
    /// Raw logits for logistic regression; post-ReLU activations otherwise.
    Embedding,
}

/// A fitted model. Use [`Classifier::load`] to recover the ordered
/// feature and label names along with the inference parameters.
#[derive(Debug)]
pub struct Classifier {
    shape: Shape,
    weights: Vec<f32>,
}

impl Classifier {
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Choose the largest finite value in a probability or score row.
    /// Ties, including signed zeros, go to the smallest class ID.
    pub fn class(&self, scores: &[f32]) -> Result<usize> {
        ensure!(
            scores.len() == self.shape.classes && scores.iter().all(|x| x.is_finite()),
            "expected one finite score per class"
        );
        Ok(first_max(scores.iter().copied()))
    }

    /// Row-major `[features, D], [D]`, then (ReLU only) `[D, classes],
    /// [classes]`, concatenated. D = shape.embedding_width().
    pub fn parameters(&self) -> &[f32] {
        &self.weights
    }

    /// Take ownership of a complete inference checkpoint without copying.
    pub fn from_parameters(shape: Shape, weights: Vec<f32>) -> Result<Self> {
        ensure!(
            weights.len() == shape.parameter_count()?,
            "parameter count mismatch"
        );
        ensure!(weights.iter().all(|w| w.is_finite()), "non-finite weight");
        Ok(Self { shape, weights })
    }

    fn project(&self, row: impl Iterator<Item = (u32, f32)>, first: &mut [f64]) -> Result<()> {
        let d = self.shape.embedding_width();
        let bias = self.shape.features * d;
        for (v, &b) in first.iter_mut().zip(&self.weights[bias..]) {
            *v = f64::from(b);
        }
        for (i, x) in row {
            let offset = i as usize * d;
            for (v, &w) in first.iter_mut().zip(&self.weights[offset..offset + d]) {
                *v += f64::from(x) * f64::from(w);
            }
        }
        ensure!(first.iter().all(|x| x.is_finite()), "non-finite projection");
        if self.shape.hidden() > 0 {
            for h in first {
                *h = h.max(0.);
            }
        }
        Ok(())
    }

    fn forward(&self, row: impl Iterator<Item = (u32, f32)>, work: &mut Scratch) -> Result<()> {
        if work.hidden.is_empty() {
            return self.project(row, &mut work.output);
        }
        self.project(row, &mut work.hidden)?;
        let d = work.hidden.len();
        let head = &self.weights[(self.shape.features + 1) * d..];
        let c = self.shape.classes;
        for (v, &b) in work.output.iter_mut().zip(&head[d * c..]) {
            *v = f64::from(b);
        }
        for (&h, weights) in work.hidden.iter().zip(head.chunks_exact(c)) {
            if h > 0. {
                for (v, &w) in work.output.iter_mut().zip(weights) {
                    *v += h * f64::from(w);
                }
            }
        }
        ensure!(
            work.output.iter().all(|x| x.is_finite()),
            "non-finite logits"
        );
        Ok(())
    }

    // Consume p - one_hot(y). Compute each hidden delta before mutating its
    // outgoing weights. The CSR invariant gives one visit per active feature.
    #[cfg(feature = "train")]
    fn backward(
        &mut self,
        row: impl Iterator<Item = (u32, f32)>,
        work: &mut Scratch,
        mut update: impl FnMut(usize, &mut f32, f64) -> Result<()>,
    ) -> Result<()> {
        let d = self.shape.embedding_width();
        let bias = self.shape.features * d;
        let delta = if work.hidden.is_empty() {
            &work.output
        } else {
            let c = self.shape.classes;
            let head = bias + d;
            for (j, h) in work.hidden.iter_mut().enumerate() {
                if *h == 0. {
                    continue;
                }
                let mut dh = 0.;
                for (k, &error) in work.output.iter().enumerate() {
                    let index = head + j * c + k;
                    let w = &mut self.weights[index];
                    dh += f64::from(*w) * error;
                    update(index, w, *h * error)?;
                }
                *h = dh;
            }
            for (k, &error) in work.output.iter().enumerate() {
                let index = head + d * c + k;
                update(index, &mut self.weights[index], error)?;
            }
            &work.hidden
        };
        for (offset, scale) in row
            .map(|(i, x)| (i as usize * d, f64::from(x)))
            .chain(std::iter::once((bias, 1.)))
        {
            for (j, &g) in delta.iter().enumerate() {
                if g != 0. {
                    update(offset + j, &mut self.weights[offset + j], scale * g)?;
                }
            }
        }
        Ok(())
    }

    /// One probability per class, in label order. Budget includes scratch.
    pub fn predict_proba(&self, x: &CsrMatrix, max_bytes: usize) -> Result<DenseMatrix> {
        self.collect(x, Output::Probabilities, max_bytes)
    }

    /// Class probabilities for dense rows in the same feature order as training.
    /// The model can have been fitted on either dense or CSR rows.
    pub fn predict_proba_dense(&self, x: &DenseMatrix, max_bytes: usize) -> Result<DenseMatrix> {
        self.collect(x, Output::Probabilities, max_bytes)
    }

    /// Raw logits (logistic) or post-ReLU activations. Budget includes scratch.
    pub fn embed(&self, x: &CsrMatrix, max_bytes: usize) -> Result<DenseMatrix> {
        self.collect(x, Output::Embedding, max_bytes)
    }

    /// The same logits or post-ReLU activations as [`Self::embed`], from dense inputs.
    pub fn embed_dense(&self, x: &DenseMatrix, max_bytes: usize) -> Result<DenseMatrix> {
        self.collect(x, Output::Embedding, max_bytes)
    }

    fn width(&self, output: Output) -> usize {
        match output {
            Output::Probabilities => self.shape.classes,
            Output::Embedding => self.shape.embedding_width(),
        }
    }

    fn collect(&self, x: &impl Rows, output: Output, max_bytes: usize) -> Result<DenseMatrix> {
        let width = self.width(output);
        let mut scorer = Scorer::new(self, x.shape(), output, max_bytes, true)?;
        let mut values = Vec::new();
        values.try_reserve_exact(product(x.shape().0, width)?)?;
        scorer.stream(x, |_, row| {
            values.extend_from_slice(row);
            Ok(())
        })?;
        DenseMatrix::from_flat(width, values)
    }

    /// Emit one borrowed vector per input row, in order. Stops on first error.
    pub fn stream(
        &self,
        x: &CsrMatrix,
        output: Output,
        max_bytes: usize,
        emit: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        Scorer::new(self, x.shape(), output, max_bytes, false)?.stream(x, emit)
    }

    /// Stream dense inputs in order, reusing a single row of output storage.
    pub fn stream_dense(
        &self,
        x: &DenseMatrix,
        output: Output,
        max_bytes: usize,
        emit: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        Scorer::new(self, x.shape(), output, max_bytes, false)?.stream(x, emit)
    }
}

#[cfg(all(test, feature = "train"))]
mod tests;
