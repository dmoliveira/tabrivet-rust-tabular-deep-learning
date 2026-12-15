//! A small residual MLP. LibTorch supplies the operators and autograd.
//! Named state lives here so the checkpoint format can outlive a backend.
use super::{TrainingStep, initialize};
use crate::config::{RankWeighting, Task, Training};
use crate::data::{Batch, Profile};
use anyhow::{Context, Result, ensure};
use tch::{Device, Kind, Reduction, Tensor};

pub(crate) struct Network {
    pub weights: Vec<Tensor>,
    device: Device,
}

impl Network {
    pub fn new(profile: &Profile, seed: u64, device: Device) -> Result<Self> {
        profile.validate()?;
        // Initialize on the host with a local RNG, independent of LibTorch's global state.
        let mut weights = vec![];
        for (shape, values) in initialize(profile, seed) {
            weights.push(Tensor::f_from_slice(&values)?.f_view(shape.as_slice())?);
        }
        Self::load(weights, device, true)
    }

    pub fn load(weights: Vec<Tensor>, device: Device, trainable: bool) -> Result<Self> {
        let weights = weights
            .into_iter()
            .map(|t| t.f_to_device(device)?.f_set_requires_grad(trainable))
            .collect::<tch::Result<_>>()?;
        Ok(Self { weights, device })
    }

    pub fn snapshot(&self) -> Result<Vec<Tensor>> {
        tch::no_grad(|| {
            self.weights
                .iter()
                .map(|t| {
                    let detached = t.f_detach()?;
                    Ok(if self.device == Device::Cpu {
                        detached.f_detach_copy()?
                    } else {
                        detached.f_to_device(Device::Cpu)?
                    })
                })
                .collect()
        })
    }

    fn hidden(&self, values: &[f32], rows: usize, step: TrainingStep) -> Result<Tensor> {
        let inputs = Tensor::f_from_slice(values)?.f_view([rows as i64, -1])?;
        let inputs = if self.device == Device::Cpu {
            inputs
        } else {
            inputs.f_to_device(self.device)?
        };
        let mut layers = self.weights.as_chunks::<2>().0.iter();
        let input = layers.next().context("missing input layer")?;
        layers.next_back().context("missing output layer")?;
        let mask = |x: Tensor, layer| -> Result<Tensor> {
            let Some(draws) = step.mask(layer, 0) else {
                return Ok(x);
            };
            let values: Vec<_> = draws.take(x.numel()).collect();
            let factors = Tensor::f_from_slice(&values)?
                .f_view([rows as i64, -1])?
                .f_to_device(self.device)?;
            Ok(x.f_mul(&factors)?)
        };
        let mut x = mask(inputs.f_linear(&input[0], Some(&input[1]))?.f_silu()?, 0)?;
        for (i, pair) in layers.enumerate() {
            let delta = x.f_linear(&pair[0], Some(&pair[1]))?.f_silu()?;
            x = x.f_add(&mask(delta, i + 1)?)?;
        }
        Ok(x)
    }

    fn forward(&self, values: &[f32], rows: usize, step: TrainingStep) -> Result<Tensor> {
        let x = self.hidden(values, rows, step)?;
        self.project(&x)
    }

    fn project(&self, x: &Tensor) -> Result<Tensor> {
        let output = &self.weights[self.weights.len() - 2..];
        Ok(x.f_linear(&output[0], Some(&output[1]))?)
    }

    pub fn score_embeddings(&self, vectors: &crate::Embeddings) -> Result<Vec<f32>> {
        tch::no_grad(|| {
            let (rows, width) = vectors.shape();
            let x = Tensor::f_from_slice(vectors.as_flat())?
                .f_view([rows as i64, width as i64])?
                .f_to_device(self.device)?;
            Self::copy(self.project(&x)?)
        })
    }

    pub fn logits(&self, batch: &Batch) -> Result<Vec<f32>> {
        self.score(&batch.x, batch.y.len())
    }

    pub fn score(&self, values: &[f32], rows: usize) -> Result<Vec<f32>> {
        tch::no_grad(|| Self::copy(self.forward(values, rows, TrainingStep::default())?))
    }

    pub fn embed(&self, values: &[f32], rows: usize) -> Result<Vec<f32>> {
        tch::no_grad(|| Self::copy(self.hidden(values, rows, TrainingStep::default())?))
    }

    fn copy(tensor: Tensor) -> Result<Vec<f32>> {
        let mut values = vec![0.0_f32; tensor.numel()];
        tensor.f_copy_data(&mut values, tensor.numel())?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite model output, check feature scale and learning rate"
        );
        Ok(values)
    }

    pub fn backward(&self, profile: &Profile, batch: &Batch, step: TrainingStep) -> Result<f64> {
        let mut outputs = self.forward(&batch.x, batch.y.len(), step)?;
        if profile.schema.task == Task::Ranking && step.rank_weighting == RankWeighting::NdcgAt10 {
            // Use host ranks for stable ties across devices. Differentiate a
            // zero-valued linear form with the supplied slopes, avoiding a
            // float32 subtraction of scores at opposite extremes.
            let detached = outputs.f_detach()?;
            let mut gradient = Self::copy(detached.f_to_device(Device::Cpu)?)?;
            let loss = crate::ranking::swap_gradient(&batch.y, &mut gradient, step.pair_seed)?;
            let slopes = Tensor::f_from_slice(&gradient)?
                .f_view(outputs.size().as_slice())?
                .f_to_device(self.device)?;
            outputs
                .f_sub(&detached)?
                .f_mul(&slopes)?
                .f_sum(Kind::Float)?
                .f_backward()?;
            return Ok(loss);
        }
        // Keep physical dropout offsets, then remove inactive rows before
        // computing losses. Multiplying an overflowing square by zero is NaN.
        let selected;
        let targets = if batch.weights.contains(&0.) {
            ensure!(
                outputs.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0,
                "non-finite logits, reduce learning_rate"
            );
            let (indices, labels): (Vec<_>, Vec<_>) = batch
                .weights
                .iter()
                .enumerate()
                .filter(|&(_, &w)| w > 0.)
                .map(|(i, _)| (i as i64, batch.y[i]))
                .unzip();
            let indices = Tensor::f_from_slice(&indices)?.f_to_device(self.device)?;
            outputs = outputs.f_index_select(0, &indices)?;
            selected = labels;
            selected.as_slice()
        } else {
            batch.y.as_slice()
        };
        // Apply true-label weights to the whole row, including smoothing.
        // Torch's class argument instead weights each smoothed target term.
        let reduction = if step.weighted() {
            Reduction::None
        } else {
            Reduction::Mean
        };
        let reduce = |terms: Tensor| {
            if step.weighted() {
                Ok(terms)
            } else {
                terms.f_mean(Kind::Float)
            }
        };
        let loss = match profile.schema.task {
            Task::Regression | Task::Quantile => {
                let labels: Vec<_> = targets
                    .iter()
                    .map(|&v| profile.target.normalize(v))
                    .collect();
                let y = Tensor::f_from_slice(&labels)?.f_to_device(self.device)?;
                let scores = outputs.f_view([-1])?;
                if let Some(q) = profile.schema.quantile {
                    let e = y.f_sub(&scores)?;
                    let terms = e.f_mul_scalar(q)?.f_maximum(&e.f_mul_scalar(q - 1.)?)?;
                    // At an exact tie, match the native zero subgradient.
                    reduce(if batch.weights.is_empty() {
                        terms
                    } else {
                        terms.f_masked_fill(&e.f_eq(0.)?, 0.)?
                    })?
                } else if let Some(delta) = step.huber_delta {
                    scores.f_huber_loss(&y, reduction, delta)?
                } else {
                    scores.f_mse_loss(&y, reduction)?
                }
            }
            Task::Poisson => {
                let limit = super::LOG_RATE_LIMIT;
                let log_rate = outputs.f_view([-1])?.f_clamp(-limit, limit)?;
                let y = Tensor::f_from_slice(targets)?.f_to_device(self.device)?;
                reduce(log_rate.f_exp()?.f_sub(&y.f_mul(&log_rate)?)?)?
            }
            Task::Binary => {
                let mut y = Tensor::f_from_slice(targets)?.f_to_device(self.device)?;
                if step.smoothing > 0. {
                    y = y
                        .f_mul_scalar(1. - step.smoothing)?
                        .f_add_scalar(0.5 * step.smoothing)?;
                }
                outputs
                    .f_view([-1])?
                    .f_binary_cross_entropy_with_logits::<&Tensor>(&y, None, None, reduction)?
            }
            Task::Multiclass => {
                let y = Tensor::f_from_slice(targets)?
                    .f_to_kind(Kind::Int64)?
                    .f_to_device(self.device)?;
                outputs.f_cross_entropy_loss::<&Tensor>(
                    &y,
                    None,
                    reduction,
                    -100,
                    step.smoothing,
                )?
            }
            Task::Ranking => {
                let (high, low): (Vec<_>, Vec<_>) =
                    crate::ranking::pairs(&batch.y, step.pair_seed)?
                        .map(|(a, b)| (a as i64, b as i64))
                        .unzip();
                let select = |indices: &[i64]| -> Result<Tensor> {
                    let indices = Tensor::f_from_slice(indices)?.f_to_device(self.device)?;
                    Ok(outputs.f_index_select(0, &indices)?)
                };
                select(&low)?
                    .f_sub(&select(&high)?)?
                    .f_softplus()?
                    .f_mean(Kind::Float)?
            }
        };
        let loss = if step.weighted() {
            let weights: Vec<_> = batch
                .y
                .iter()
                .enumerate()
                .map(|(i, &y)| step.weight(i, y) as f32)
                .filter(|&w| w > 0.)
                .collect();
            ensure!(
                loss.size() == [weights.len() as i64],
                "expected one loss per active row"
            );
            let weights = Tensor::f_from_slice(&weights)?.f_to_device(self.device)?;
            loss.f_mul(&weights)?
                .f_sum(Kind::Float)?
                .f_div_scalar(step.divisor(&batch.y))?
        } else {
            loss
        };
        let value = loss.f_double_value(&[])?;
        ensure!(
            value.is_finite(),
            "non-finite loss, reduce learning_rate or check your data"
        );
        loss.f_backward()?;
        Ok(value)
    }
}

/// Explicit first and second moments enable exact continuation at an update boundary.
/// The defaults match torch.optim.AdamW with betas (0.9, 0.999), epsilon 1e-8.
pub(crate) struct AdamW {
    pub first: Vec<Tensor>,
    pub second: Vec<Tensor>,
}

impl AdamW {
    pub fn new(net: &Network) -> Result<Self> {
        let zeros = || {
            net.weights
                .iter()
                .map(Tensor::f_zeros_like)
                .collect::<tch::Result<_>>()
        };
        Ok(Self {
            first: zeros()?,
            second: zeros()?,
        })
    }

    pub fn step(&mut self, net: &mut Network, settings: &Training, step: u64) -> Result<()> {
        ensure!(step > 0, "optimizer steps start at one");
        let lr = settings.next_learning_rate(step - 1);
        let step_size = lr / (1. - 0.9f64.powf(step as f64));
        let correction = (1. - 0.999f64.powf(step as f64)).sqrt();
        let decay = 1. - lr * settings.weight_decay;
        tch::no_grad(|| {
            if let Some(limit) = settings.clip_norm {
                let norms = net
                    .weights
                    .iter()
                    .map(|w| w.grad().f_norm())
                    .collect::<tch::Result<Vec<_>>>()?;
                let norm = Tensor::f_stack(&norms, 0)?.f_norm()?.f_double_value(&[])?;
                ensure!(norm.is_finite(), "non-finite gradient norm");
                if norm > limit {
                    for w in &net.weights {
                        let _ = w.grad().f_mul_scalar_(limit / norm)?;
                    }
                }
            }
            for ((w, m), v) in net
                .weights
                .iter_mut()
                .zip(&mut self.first)
                .zip(&mut self.second)
            {
                let g = w.grad();
                let _ = m.f_lerp_(&g, 0.1)?;
                let _ = v.f_mul_scalar_(0.999)?;
                let _ = v.f_add_(&g.f_square()?.f_mul_scalar(0.001)?)?;
                let denom = v.f_sqrt()?.f_div_scalar(correction)?.f_add_scalar(1e-8)?;
                let update = m.f_div(&denom)?.f_mul_scalar(step_size)?;
                let _ = w.f_mul_scalar_(decay)?;
                let _ = w.f_sub_(&update)?;
                w.zero_grad();
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adamw_agrees_with_python_torch_reference() -> Result<()> {
        let w = Tensor::f_from_slice(&[0.25_f32, -0.5, 4.0])?.f_set_requires_grad(true)?;
        let mut net = Network {
            weights: vec![w],
            device: Device::Cpu,
        };
        let mut opt = AdamW::new(&net)?;
        let original = net.snapshot()?;
        for i in 1..=10 {
            let x = i as f32;
            let grad = Tensor::f_from_slice(&[x * 0.2 - 1., 0.5 - x * 0.001, 0.])?;
            net.weights[0].f_dot(&grad)?.f_backward()?;
            opt.step(&mut net, &Training::default(), i)?;
        }
        // Captured with torch.optim.AdamW(foreach=False, lr=.003, weight_decay=.01).
        for (tensor, reference) in [
            (&net.weights[0], [0.263591945, -0.529826224, 3.998800755]),
            (&opt.first[0], [0.176299632, 0.321522683, 0.]),
            (&opt.second[0], [0.003388038, 0.002434329, 0.]),
            (&original[0], [0.25, -0.5, 4.]),
        ] {
            for (j, want) in reference.iter().enumerate() {
                assert!((tensor.f_double_value(&[j as i64])? - want).abs() < 1e-6);
            }
        }
        Ok(())
    }
}
