//! Safe Rust reverse-mode differentiation for the fixed residual architecture.
//! Matrices are row-major. ndarray uses the Rust matrixmultiply kernel (no BLAS).
use super::{Network, Pool, TrainingStep, initialize, pool, shard};
use crate::{
    config::{RankWeighting, Task, Training},
    data::{Batch, Profile},
};
use anyhow::{Result, ensure};
use ndarray::{ArrayView2, ArrayViewMut2, linalg::general_mat_mul};
use rayon::prelude::*;

#[cfg(test)]
mod masked_tests;
mod shared;

pub(crate) type Tensor = Vec<f32>;

fn matrix(values: &[f32], rows: usize) -> ArrayView2<'_, f32> {
    ArrayView2::from_shape((rows, values.len() / rows), values).expect("validated matrix")
}

fn matrix_mut(values: &mut [f32], rows: usize) -> ArrayViewMut2<'_, f32> {
    ArrayViewMut2::from_shape((rows, values.len() / rows), values).expect("validated matrix")
}

fn zeros(weights: &[Tensor]) -> Vec<Tensor> {
    weights.iter().map(|t| vec![0.; t.len()]).collect()
}

#[derive(Default)]
struct Activation {
    values: Tensor,
    derivative: Tensor,
}

/// Each shard owns its gradient and reuses its activation tape across updates.
struct Worker {
    layers: Vec<Activation>,
    delta: Tensor,
    incoming: Tensor,
    scaled: Tensor,
    gradients: Vec<Tensor>,
    loss: f64,
}

// The first `hidden` pairs are common. Select exactly one head without
// copying weights or building a temporary layer list for each pass.
#[derive(Clone, Copy)]
struct Pass<'a> {
    layers: &'a [[Tensor; 2]],
    member: usize,
}

impl<'a> Pass<'a> {
    fn layers(self, hidden: usize) -> impl DoubleEndedIterator<Item = (usize, &'a [Tensor; 2])> {
        let head = hidden + self.member;
        self.layers[..hidden]
            .iter()
            .enumerate()
            .chain(std::iter::once((head, &self.layers[head])))
    }
}

impl Worker {
    fn new(weights: &[Tensor], hidden: usize) -> Self {
        Self {
            layers: (0..hidden).map(|_| Activation::default()).collect(),
            delta: vec![],
            incoming: vec![],
            scaled: vec![],
            gradients: zeros(weights),
            loss: 0.,
        }
    }

    fn forward(
        &mut self,
        pass: Pass<'_>,
        x: &[f32],
        n: usize,
        first_row: usize,
        step: TrainingStep,
    ) {
        let hidden = self.layers.len();
        for (i, [w, bias]) in pass.layers(hidden) {
            let (previous, rest) = self.layers.split_at_mut(i.min(hidden));
            let input = previous.last().map_or(x, |a| a.values.as_slice());
            let width = bias.len();
            let output = match rest.first_mut() {
                Some(layer) => &mut layer.values,
                None => &mut self.delta,
            };
            output.resize(n * width, 0.);
            general_mat_mul(
                1.,
                &matrix(input, n),
                &matrix(w, width).t(),
                0.,
                &mut matrix_mut(output, n),
            );
            for row in output.chunks_exact_mut(width) {
                for (v, b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            }
            if let Some(layer) = rest.first_mut() {
                layer.derivative.resize(n * width, 0.);
                for (v, d) in layer.values.iter_mut().zip(&mut layer.derivative) {
                    let s = 1. / (1. + (-*v).exp());
                    *v *= s;
                    *d = s + *v * (1. - s);
                }
                // Mask only the learned branch. Fold the same multiplier
                // into the tape instead of retaining a separate mask.
                if let Some(mask) = step.mask(i, first_row * width) {
                    for ((v, d), m) in layer.values.iter_mut().zip(&mut layer.derivative).zip(mask)
                    {
                        *v *= m;
                        *d *= m;
                    }
                }
                if i > 0 {
                    for (v, &skip) in layer.values.iter_mut().zip(input) {
                        *v += skip;
                    }
                }
            }
        }
    }

    // self.delta holds the output derivative. For ranking it was computed
    // jointly across all shards, including pairs spanning two workers.
    fn backprop(&mut self, pass: Pass<'_>, x: &[f32], n: usize) {
        let hidden = self.layers.len();
        for (i, [w, bias]) in pass.layers(hidden).rev() {
            let width = bias.len();
            let input = if i == 0 {
                x
            } else {
                &self.layers[i.min(hidden) - 1].values
            };
            let residual = i < hidden;
            if residual {
                self.delta.resize(n * width, 0.);
                for ((dz, &dh), &d) in self
                    .delta
                    .iter_mut()
                    .zip(&self.incoming)
                    .zip(&self.layers[i].derivative)
                {
                    *dz = dh * d;
                }
            }
            let [dw, db] = &mut self.gradients.as_chunks_mut::<2>().0[i];
            let dz = matrix(&self.delta, n);
            // Each head is written once. The first pass overwrites the
            // trunk gradients; subsequent members add in declared order.
            let accumulate = residual && pass.member != 0;
            general_mat_mul(
                1.,
                &dz.t(),
                &matrix(input, n),
                f32::from(accumulate),
                &mut matrix_mut(dw, width),
            );
            if !accumulate {
                db.fill(0.);
            }
            for row in self.delta.chunks_exact(width) {
                for (g, dy) in db.iter_mut().zip(row) {
                    *g += dy;
                }
            }
            if i > 0 {
                // A residual connection contributes the incoming derivative
                // unchanged. GEMM's beta adds it without a separate copy.
                self.incoming.resize(input.len(), 0.);
                general_mat_mul(
                    1.,
                    &dz,
                    &matrix(w, width),
                    f32::from(residual),
                    &mut matrix_mut(&mut self.incoming, n),
                );
            }
        }
    }
}

/// Replace logits with d(loss)/d(logit). Shards share one global denominator,
/// so the final short shard has the same per-row weight as the others.
fn loss_gradient(
    profile: &Profile,
    y: &[f32],
    logits: &mut [f32],
    total: f64,
    step: TrainingStep,
) -> Result<f64> {
    if let Some(cells) = step.cells {
        return cells.backward(logits);
    }
    ensure!(
        logits.iter().all(|x| x.is_finite()),
        "non-finite logits, reduce learning_rate"
    );
    let mut loss = 0.;
    match profile.schema.task {
        Task::Regression | Task::Quantile => {
            for (i, (z, &target)) in logits.iter_mut().zip(y).enumerate() {
                let weight = step.weight(i, target);
                if weight == 0. {
                    *z = 0.;
                    continue;
                }
                let error = f64::from(*z) - f64::from(profile.target.normalize(target));
                let (value, slope) = if let Some(q) = profile.schema.quantile {
                    let slope = if error > 0. {
                        1. - q
                    } else if error < 0. {
                        -q
                    } else {
                        0.
                    };
                    (error * slope, slope)
                } else if let Some(delta) = step.huber_delta {
                    // Integrating the clipped residual gives e²/2 inside
                    // the threshold and δ(|e| − δ/2) in either tail.
                    let slope = error.clamp(-delta, delta);
                    (slope * (error - 0.5 * slope), slope)
                } else {
                    (error * error, 2. * error)
                };
                loss += weight * value;
                *z = (weight * slope) as f32;
            }
        }
        Task::Poisson => {
            let limit = super::LOG_RATE_LIMIT;
            for (i, (z, &target)) in logits.iter_mut().zip(y).enumerate() {
                let weight = step.weight(i, target);
                let raw = f64::from(*z);
                let log_rate = raw.clamp(-limit, limit);
                let rate = log_rate.exp();
                // Omit log(y!), a constant independent of the model.
                loss += weight * (rate - f64::from(target) * log_rate);
                *z = if raw == log_rate {
                    (weight * (rate - f64::from(target))) as f32
                } else {
                    0.
                };
            }
        }
        Task::Binary => {
            for (i, (z, &target)) in logits.iter_mut().zip(y).enumerate() {
                let x = f64::from(*z);
                let y = f64::from(target) * (1. - step.smoothing) + 0.5 * step.smoothing;
                let weight = step.weight(i, target);
                loss += weight * (x.max(0.) - x * y + (-x.abs()).exp().ln_1p());
                *z = weight as f32 * (1. / (1. + (-*z).exp()) - y as f32);
            }
        }
        Task::Multiclass => {
            for (i, (row, &target)) in logits
                .chunks_exact_mut(profile.schema.outputs())
                .zip(y)
                .enumerate()
            {
                let weight = step.weight(i, target);
                if weight == 0. {
                    row.fill(0.);
                    continue;
                }
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let correct_gap = f64::from(max) - f64::from(row[target as usize]);
                let uniform = step.smoothing / row.len() as f64;
                loss += weight * ((1. - step.smoothing) * correct_gap);
                if step.smoothing != 0. {
                    loss += weight
                        * uniform
                        * row
                            .iter()
                            .map(|&v| f64::from(max) - f64::from(v))
                            .sum::<f64>();
                }
                let mut sum = 0.;
                for z in row.iter_mut() {
                    *z = (*z - max).exp();
                    sum += *z;
                }
                loss += weight * f64::from(sum).ln();
                let weight = weight as f32;
                for z in row.iter_mut() {
                    *z = weight * (*z / sum - uniform as f32);
                }
                row[target as usize] -= weight * (1. - step.smoothing) as f32;
            }
        }
        Task::Ranking => unreachable!("ranking uses a query-wide gradient"),
    }
    ensure!(
        loss.is_finite(),
        "non-finite loss, check training labels and learning_rate"
    );
    if total != 1. {
        let scale = 1. / total as f32;
        for z in logits {
            *z *= scale;
        }
    }
    Ok(loss / total)
}

/// The optimizer needs the derivative on every update, but only checkpoint
/// records need the scalar loss. Keep the pre-update scores until the caller
/// knows whether a checkpoint (including an interrupt) was requested.
pub(crate) enum BatchLoss<'a> {
    Scalar(f64),
    Ranking {
        scores: Vec<f32>,
        labels: &'a [f32],
        seed: u64,
    },
}

impl BatchLoss<'_> {
    pub fn value(self) -> Result<f64> {
        match self {
            Self::Scalar(loss) => Ok(loss),
            Self::Ranking {
                scores,
                labels,
                seed,
            } => {
                // Replay the same offsets. No forward pass or pair list is needed.
                let pairs = crate::ranking::pairs(labels, seed)?;
                let n = pairs.len();
                let mut loss = 0.;
                for (high, low) in pairs {
                    let diff = f64::from(scores[low]) - f64::from(scores[high]);
                    loss += diff.max(0.) + (-diff.abs()).exp().ln_1p();
                }
                Ok(loss / n as f64)
            }
        }
    }
}

fn ranking_gradient<'a>(
    labels: &'a [f32],
    logits: &mut [f32],
    seed: u64,
    weighting: RankWeighting,
) -> Result<BatchLoss<'a>> {
    if weighting == RankWeighting::NdcgAt10 {
        // Capture the scalar with the gradient while the top ten are known.
        return Ok(BatchLoss::Scalar(crate::ranking::swap_gradient(
            labels, logits, seed,
        )?));
    }
    // Finite f32 logits imply finite f64 differences and softplus sums
    // (at most 4096 terms). Validate even on updates that won't be logged.
    ensure!(
        logits.iter().all(|x| x.is_finite()),
        "non-finite logits, reduce learning_rate"
    );
    let pairs = crate::ranking::pairs(labels, seed)?;
    let scale = 1. / pairs.len() as f32;
    let scores = logits.to_vec();
    logits.fill(0.);
    for (high, low) in pairs {
        let diff = f64::from(scores[low]) - f64::from(scores[high]);
        let g = (1. / (1. + (-diff).exp())) as f32;
        logits[high] -= g;
        logits[low] += g;
    }
    for z in logits {
        *z *= scale;
    }
    Ok(BatchLoss::Ranking {
        scores,
        labels,
        seed,
    })
}

pub(crate) struct Trainer {
    pub weights: Vec<Tensor>,
    workers: Vec<Worker>,
    pool: Pool,
}

impl Trainer {
    pub fn new(profile: &Profile, seed: u64, threads: usize) -> Result<Self> {
        profile.validate()?;
        let weights = initialize(profile, seed)
            .map(|(_, values)| values)
            .collect();
        Self::load(weights, threads)
    }

    pub fn load(weights: Vec<Tensor>, threads: usize) -> Result<Self> {
        Ok(Self {
            weights,
            workers: vec![],
            pool: pool(threads)?,
        })
    }

    pub fn scorer(&self) -> Network {
        Network::from_weights(&self.weights, self.pool.clone())
    }

    pub fn snapshot(&self) -> Result<Vec<Tensor>> {
        Ok(self.weights.clone())
    }

    pub fn backward<'a>(
        &mut self,
        profile: &Profile,
        batch: &'a Batch,
        step: TrainingStep,
    ) -> Result<BatchLoss<'a>> {
        let n = batch.y.len();
        let total = step.divisor(&batch.y);
        let weights = &self.weights;
        // Avoid launching tiny jobs. Bound replicated gradients at 64 MiB,
        // independent of the configured thread count.
        let parameters: usize = weights.iter().map(Vec::len).sum();
        let workers = self
            .pool
            .as_ref()
            .map_or(1, |p| p.current_num_threads())
            .min(n / 64)
            .min((64 << 20) / (4 * parameters))
            .max(1);
        while self.workers.len() < workers {
            self.workers
                .push(Worker::new(weights, profile.model.blocks + 1));
        }
        let active = &mut self.workers[..workers];
        let (layers, factors) = weights.as_chunks::<2>();
        let pass = Pass { layers, member: 0 };
        let mut ranking_loss = None;
        if let [factors] = factors {
            let run = |(i, worker): (usize, &mut Worker)| {
                let rows = shard(n, workers, i);
                worker.shared(profile, batch, rows, step, total, (layers, factors))
            };
            if workers == 1 {
                run((0, &mut active[0]))?;
            } else {
                self.pool
                    .as_ref()
                    .expect("parallel budget")
                    .install(|| active.par_iter_mut().enumerate().try_for_each(run))?;
            }
        } else if workers == 1 {
            let worker = &mut active[0];
            worker.forward(pass, &batch.x, n, 0, step);
            if profile.schema.task == Task::Ranking {
                ranking_loss = Some(ranking_gradient(
                    &batch.y,
                    &mut worker.delta,
                    step.pair_seed,
                    step.rank_weighting,
                )?);
            } else {
                worker.loss = loss_gradient(profile, &batch.y, &mut worker.delta, total, step)?;
            }
            worker.backprop(pass, &batch.x, n);
        } else {
            let width = profile.inputs();
            let inputs = |r: &std::ops::Range<usize>| &batch.x[r.start * width..r.end * width];
            self.pool.as_ref().expect("parallel budget").install(|| {
                if profile.schema.task == Task::Ranking {
                    // Score shards in parallel, then form one query-wide loss.
                    // Only one score per row crosses this barrier.
                    active.par_iter_mut().enumerate().for_each(|(i, worker)| {
                        let r = shard(n, workers, i);
                        worker.forward(pass, inputs(&r), r.len(), r.start, step);
                    });
                    let mut scores = Vec::with_capacity(n);
                    for worker in active.iter() {
                        scores.extend_from_slice(&worker.delta);
                    }
                    ranking_loss = Some(ranking_gradient(
                        &batch.y,
                        &mut scores,
                        step.pair_seed,
                        step.rank_weighting,
                    )?);
                    active.par_iter_mut().enumerate().for_each(|(i, worker)| {
                        let r = shard(n, workers, i);
                        worker.delta.copy_from_slice(&scores[r.clone()]);
                        worker.backprop(pass, inputs(&r), r.len());
                    });
                    return Ok::<(), anyhow::Error>(());
                }
                active
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each(|(i, worker)| {
                        let r = shard(n, workers, i);
                        let x = inputs(&r);
                        worker.forward(pass, x, r.len(), r.start, step);
                        worker.loss = loss_gradient(
                            profile,
                            &batch.y[r.clone()],
                            &mut worker.delta,
                            total,
                            step.shard(r.clone()),
                        )?;
                        worker.backprop(pass, x, r.len());
                        Ok(())
                    })
            })?;
        }
        if workers > 1 {
            // Fixed merge order: scheduling cannot change a resumed run.
            let (first, rest) = active.split_first_mut().expect("one or more workers");
            for worker in rest {
                for (sum, part) in first.gradients.iter_mut().zip(&worker.gradients) {
                    for (a, b) in sum.iter_mut().zip(part) {
                        *a += b;
                    }
                }
            }
        }
        Ok(ranking_loss.unwrap_or_else(|| BatchLoss::Scalar(active.iter().map(|w| w.loss).sum())))
    }
}

pub(crate) struct AdamW {
    pub first: Vec<Tensor>,
    pub second: Vec<Tensor>,
}

impl AdamW {
    pub fn new(net: &Trainer) -> Result<Self> {
        Ok(Self {
            first: zeros(&net.weights),
            second: zeros(&net.weights),
        })
    }

    pub fn step(&mut self, net: &mut Trainer, settings: &Training, step: u64) -> Result<()> {
        ensure!(step > 0, "optimizer steps start at one");
        let lr = settings.next_learning_rate(step - 1);
        if let Some(limit) = settings.clip_norm {
            // Reduce across tensors *after* reducing across workers.
            let gradients = &mut net.workers[0].gradients;
            let norm = gradients
                .iter()
                .flatten()
                .map(|&g| f64::from(g).powi(2))
                .sum::<f64>()
                .sqrt();
            ensure!(norm.is_finite(), "non-finite gradient norm");
            if norm > limit {
                let factor = (limit / norm) as f32;
                for g in gradients.iter_mut().flatten() {
                    *g *= factor;
                }
            }
        }
        let step_size = (lr / (1. - 0.9f64.powf(step as f64))) as f32;
        let correction = (1. - 0.999f64.powf(step as f64)).sqrt() as f32;
        let decay = (1. - lr * settings.weight_decay) as f32;
        for (((w, g), m), v) in net
            .weights
            .iter_mut()
            .zip(&net.workers[0].gradients)
            .zip(&mut self.first)
            .zip(&mut self.second)
        {
            for (((weight, &grad), mean), variance) in w.iter_mut().zip(g).zip(m).zip(v.iter_mut())
            {
                *mean += 0.1 * (grad - *mean);
                *variance = 0.999 * *variance + 0.001 * grad * grad;
                *weight =
                    *weight * decay - step_size * (*mean / (variance.sqrt() / correction + 1e-8));
            }
            ensure!(
                v.iter().all(|x| x.is_finite()) && w.iter().all(|x| x.is_finite()),
                "non-finite update; check feature scale and learning_rate"
            );
        }
        Ok(())
    }
}

pub(crate) fn gradient_check() -> Result<()> {
    use crate::{
        config::{Model, Schema},
        data::Scale,
    };
    let scale = Scale { mean: 0., std: 1. };
    let profile = Profile {
        schema: Schema::new(Task::Regression, "y", vec!["x".into()]),
        columns: vec![scale],
        target: scale,
        vocabularies: vec![],
        piecewise_edges: vec![],
        model: Model {
            width: 3,
            blocks: 1,
            ..Model::default()
        },
    };
    let batch = Batch {
        x: vec![-1., 0., 0., 1., 1., 0.],
        y: vec![0., 0.25, 1.],
        ..Default::default()
    };
    let mut net = Trainer::new(&profile, 42, 1)?;
    net.backward(&profile, &batch, TrainingStep::default())?;
    let gradients = net.workers[0].gradients.clone();
    for (i, g) in gradients.iter().enumerate() {
        for (j, &analytic) in g.iter().enumerate() {
            let saved = net.weights[i][j];
            let mut loss = |h| -> Result<f64> {
                net.weights[i][j] = saved + h;
                let mut scores = net.scorer().logits(&batch)?;
                loss_gradient(&profile, &batch.y, &mut scores, 3., TrainingStep::default())
            };
            let finite_difference = (loss(0.001)? - loss(-0.001)?) / 0.002;
            net.weights[i][j] = saved;
            ensure!(
                (finite_difference - f64::from(analytic)).abs() < 0.001,
                "gradient self-check failed"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_gradients_match_finite_differences() -> Result<()> {
        gradient_check()
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_huber_matches_native_loss_and_gradients() -> Result<()> {
        use crate::{Schema, data::Scale};
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Huber.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let scale = Scale { mean: 0., std: 1. };
        let profile = Profile {
            schema: Schema::new(Task::Regression, "y", vec!["x".into()]),
            columns: vec![scale],
            target: scale,
            model: Default::default(),
            vocabularies: vec![],
            piecewise_edges: vec![],
        };
        let text = std::str::from_utf8(&out.stdout)?;
        assert_eq!(text.lines().count(), 81 * 12);
        // Use eighths to test both joins and fractional deltas exactly.
        for (i, line) in text.lines().enumerate() {
            let row = line
                .split_ascii_whitespace()
                .map(str::parse::<i32>)
                .collect::<Result<Vec<_>, _>>()?;
            let [e, d, twice_loss, slope] = row[..] else {
                anyhow::bail!("invalid Huber row")
            };
            assert_eq!((e, d), (i as i32 / 12 - 40, i as i32 % 12 + 1));
            let settings = Training {
                huber_delta: Some(f64::from(d) / 8.),
                ..Default::default()
            };
            let mut score = [e as f32 / 8.];
            let loss = loss_gradient(
                &profile,
                &[0.],
                &mut score,
                4.,
                TrainingStep::new(&settings, 0, profile.huber_threshold(&settings)?),
            )?;
            assert_eq!(loss * (2. * 64. * 4.), f64::from(twice_loss));
            assert_eq!(score[0] * (8. * 4.), slope as f32);
        }
        Ok(())
    }

    #[test]
    fn masked_residual_has_the_right_gradient_with_smoothed_labels() -> Result<()> {
        use crate::{Schema, config::Model, data::Scale};
        let scale = Scale { mean: 0., std: 1. };
        for task in [Task::Binary, Task::Multiclass] {
            let mut schema = Schema::new(task, "label", vec!["x".into()]);
            if task == Task::Multiclass {
                schema.classes = Some(3);
            }
            let profile = Profile {
                schema,
                columns: vec![scale],
                target: scale,
                vocabularies: vec![],
                piecewise_edges: vec![],
                model: Model {
                    width: 4,
                    blocks: 1,
                    ..Model::default()
                },
            };
            let k = profile.schema.classes.unwrap_or(2);
            let weights = [0.5, 2., 3.];
            let settings = Training {
                dropout: 0.3,
                label_smoothing: 0.15,
                class_weights: Some(weights[..k].to_vec()),
                ..Default::default()
            };
            let step = TrainingStep::new(&settings, 17, None);
            let batch = Batch {
                x: vec![1., 0., -0.4, 0., 0., 1.],
                y: vec![0., 1., (k - 1) as f32],
                ..Default::default()
            };
            let mut net = Trainer::new(&profile, 12, 1)?;
            let measured = net.backward(&profile, &batch, step)?.value()?;
            let gradients = net.workers[0].gradients.clone();
            // Independent soft-target cross-entropy, keeping the mask fixed
            // on both sides of each finite difference.
            let loss = |net: &mut Trainer| {
                let worker = &mut net.workers[0];
                let pass = Pass {
                    layers: net.weights.as_chunks::<2>().0,
                    member: 0,
                };
                worker.forward(pass, &batch.x, 3, 0, step);
                let mut total = 0.;
                for (scores, &target) in worker
                    .delta
                    .chunks_exact(profile.schema.outputs())
                    .zip(&batch.y)
                {
                    let mut binary = [0.; 2];
                    let logits = crate::metrics::class_logits(scores, &mut binary);
                    let sum = logits.iter().map(|&z| f64::from(z).exp()).sum::<f64>();
                    for (i, &z) in logits.iter().enumerate() {
                        let mass = 0.15 / k as f64 + if i == target as usize { 0.85 } else { 0. };
                        total -= f64::from(weights[target as usize])
                            * mass
                            * (f64::from(z).exp() / sum).ln();
                    }
                }
                total / f64::from(weights[0] + weights[1] + weights[k - 1])
            };
            assert!((loss(&mut net) - measured).abs() < 1e-6);
            for (i, tensor) in gradients.iter().enumerate() {
                for (j, &g) in tensor.iter().enumerate() {
                    let w = net.weights[i][j];
                    net.weights[i][j] = w + 0.001;
                    let plus = loss(&mut net);
                    net.weights[i][j] = w - 0.001;
                    let minus = loss(&mut net);
                    net.weights[i][j] = w;
                    assert!(((plus - minus) / 0.002 - f64::from(g)).abs() < 0.001);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn clips_one_global_norm_before_updating_both_moments() -> Result<()> {
        let mut net = Trainer::load(vec![vec![0.], vec![0.]], 1)?;
        net.workers.push(Worker::new(&net.weights, 0));
        net.workers[0].gradients = vec![vec![3.], vec![-4.]];
        let mut opt = AdamW::new(&net)?;
        opt.step(
            &mut net,
            &Training {
                clip_norm: Some(1.),
                ..Default::default()
            },
            1,
        )?;
        assert!((opt.first[0][0] - 0.06).abs() < 1e-7);
        assert!((opt.first[1][0] + 0.08).abs() < 1e-7);
        assert!((opt.second[0][0] - 0.00036).abs() < 1e-8);
        assert!((opt.second[1][0] - 0.00064).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn poisson_derivative_matches_independent_likelihood_and_total_batch_size() -> Result<()> {
        use crate::{Schema, data::Scale};
        let scale = Scale { mean: 4., std: 3. };
        let profile = Profile {
            schema: Schema::new(Task::Poisson, "count", vec!["x".into()]),
            columns: vec![scale],
            target: scale,
            model: Default::default(),
            vocabularies: vec![],
            piecewise_edges: vec![],
        };
        let labels = [0., 4., 23., 1., 0.];
        let scores = [-1., 0., 2., -80., 80.];
        let mut gradients = scores;
        loss_gradient(
            &profile,
            &labels,
            &mut gradients,
            13.,
            TrainingStep::default(),
        )?;
        for ((z, y), g) in scores.into_iter().zip(labels).zip(gradients) {
            let loss = |h: f64| {
                let rate = (f64::from(z) + h).clamp(-30., 30.).exp();
                (rate - f64::from(y) * rate.ln()) / 13.
            };
            let numeric = (loss(1e-5) - loss(-1e-5)) / 2e-5;
            assert!((numeric - f64::from(g)).abs() < 2e-7);
        }
        Ok(())
    }

    #[test]
    fn uneven_parallel_shards_match_the_single_batch_gradient() -> Result<()> {
        for members in [1, 3] {
            check_shards(members)?;
        }
        Ok(())
    }

    fn check_shards(shared_members: usize) -> Result<()> {
        use crate::{
            config::{Model, Schema},
            data::Scale,
        };
        let scale = Scale { mean: 0., std: 1. };
        let profile = Profile {
            schema: Schema {
                classes: Some(3),
                ..Schema::new(Task::Multiclass, "label", vec!["x".into()])
            },
            columns: vec![scale],
            target: scale,
            vocabularies: vec![],
            piecewise_edges: vec![],
            model: Model {
                width: 13,
                blocks: 2,
                shared_members,
            },
        };
        let mut batch = Batch::default();
        for i in 0..257 {
            batch.append(&profile, &[(i as f32).sin()], (i % 3) as f32)?;
        }
        let mut serial = Trainer::new(&profile, 13, 1)?;
        let mut parallel = Trainer::new(&profile, 13, 4)?;
        let mut settings = Training {
            dropout: 0.25,
            label_smoothing: 0.1,
            class_weights: Some(vec![0.5, 1., 7.]),
            ..Default::default()
        };
        for weighted in [false, true] {
            if weighted {
                // One entire shard has zero mass. The remaining shards must
                // still share one denominator, with the same dropout slots.
                settings.weight_column = Some("w".into());
                batch.weights = (0..257)
                    .map(|i| if i < 65 { 0. } else { (i % 11) as f32 })
                    .collect();
            }
            let step = TrainingStep::for_batch(&settings, 16, None, &batch)?.unwrap();
            let loss = serial.backward(&profile, &batch, step)?.value()?;
            assert!((loss - parallel.backward(&profile, &batch, step)?.value()?).abs() < 1e-6);
            for (a, b) in serial.workers[0]
                .gradients
                .iter()
                .flatten()
                .zip(parallel.workers[0].gradients.iter().flatten())
            {
                assert!((a - b).abs() < 1e-6);
            }
        }
        // Use the unsharded derivative as the reference for one joint
        // clipping factor, including all heads and input factors.
        let reference = &serial.workers[0].gradients;
        let norm = reference
            .iter()
            .flatten()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(norm > 0.);
        settings.clip_norm = Some(norm / 4.);
        let mut opt = AdamW::new(&parallel)?;
        opt.step(&mut parallel, &settings, 1)?;
        assert_eq!(reference.len(), opt.first.len());
        for ((gradient, first), second) in reference.iter().zip(&opt.first).zip(&opt.second) {
            for ((&g, &m), &v) in gradient.iter().zip(first).zip(second) {
                let clipped = g / 4.;
                assert!((m - 0.1 * clipped).abs() < 1e-7);
                assert!((v - 0.001 * clipped.powi(2)).abs() < 1e-8);
            }
        }
        Ok(())
    }

    #[test]
    fn deferred_ranking_loss_uses_pre_update_scores_and_skips_equal_grades() -> Result<()> {
        // The two preferred rows each face the same low row. Their margins
        // give likelihoods of 1/2 and 3/4, with no comparison between them.
        let mut scores = [0., 0., 3f32.ln()];
        let loss = ranking_gradient(&[0., 1., 1.], &mut scores, 0, RankWeighting::Uniform)?;
        for (actual, expected) in scores.iter().zip([0.375, -0.25, -0.125]) {
            assert!((actual - expected).abs() < 1e-7);
        }
        scores.fill(42.);
        assert!((loss.value()? + (0.5_f64 * 0.75).ln() / 2.).abs() < 1e-7);

        let mut extremes = [f32::MAX, f32::MIN];
        let loss = ranking_gradient(&[0., 1.], &mut extremes, 0, RankWeighting::Uniform)?;
        assert_eq!(extremes, [1., -1.]);
        assert_eq!(loss.value()?, 2. * f64::from(f32::MAX));
        // Even if no scalar is requested, invalid logits must fail immediately.
        assert!(
            ranking_gradient(&[0., 1.], &mut [0., f32::NAN], 0, RankWeighting::Uniform).is_err()
        );
        Ok(())
    }

    #[test]
    fn ranking_pairs_across_shards_have_one_query_denominator() -> Result<()> {
        use crate::{
            config::{Model, Schema},
            data::Scale,
        };
        let scale = Scale { mean: 0., std: 1. };
        let profile = Profile {
            schema: Schema {
                group: Some("q".into()),
                ..Schema::new(Task::Ranking, "grade", vec!["x".into()])
            },
            columns: vec![scale],
            target: scale,
            vocabularies: vec![],
            piecewise_edges: vec![],
            model: Model {
                width: 8,
                blocks: 1,
                ..Model::default()
            },
        };
        let mut batch = Batch::default();
        // All valid pairs span shards; local-only ranking cannot learn here.
        for i in 0..256 {
            batch.append(&profile, &[i as f32 / 256.], f32::from(i >= 128))?;
        }
        let mut serial = Trainer::new(&profile, 17, 1)?;
        let mut parallel = Trainer::new(&profile, 17, 4)?;
        for (update, rank_weighting) in [
            (9, RankWeighting::Uniform),
            (10, RankWeighting::Uniform),
            (9, RankWeighting::NdcgAt10),
            (10, RankWeighting::NdcgAt10),
        ] {
            let settings = Training {
                rank_weighting,
                ..Default::default()
            };
            let step = TrainingStep::new(&settings, update, None);
            let reference = serial.backward(&profile, &batch, step)?.value()?;
            let actual = parallel.backward(&profile, &batch, step)?.value()?;
            assert_eq!(parallel.workers.len(), 4);
            assert!((reference - actual).abs() < 1e-6);
            for (a, b) in serial.workers[0]
                .gradients
                .iter()
                .flatten()
                .zip(parallel.workers[0].gradients.iter().flatten())
            {
                assert!((a - b).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn native_adamw_matches_reference_after_ten_updates() -> Result<()> {
        let mut net = Trainer::load(vec![vec![0.25, -0.5, 4.]], 1)?;
        net.workers.push(Worker::new(&net.weights, 0));
        let mut optimizer = AdamW::new(&net)?;
        for i in 1..=10 {
            let x = i as f32;
            net.workers[0].gradients[0] = vec![x * 0.2 - 1., 0.5 - x * 0.001, 0.];
            optimizer.step(&mut net, &Training::default(), i)?;
        }
        // Same independent PyTorch reference as the optional backend test.
        for (tensor, reference) in [
            (&net.weights[0], [0.263591945, -0.529826224, 3.998800755]),
            (&optimizer.first[0], [0.176299632, 0.321522683, 0.]),
            (&optimizer.second[0], [0.003388038, 0.002434329, 0.]),
        ] {
            for (&value, expected) in tensor.iter().zip(reference) {
                assert!((f64::from(value) - expected).abs() < 1e-6);
            }
        }
        Ok(())
    }
}
