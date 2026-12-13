//! A bounded CPU forward pass for a single row of a small, frozen network.
//! The canonical parameters and the batch implementation remain in LibTorch.
use super::{Network, Prediction, Predictor, metrics};
use crate::data::Profile;
use anyhow::{Result, ensure};
use tch::Tensor;

const MAX_FEATURES: usize = 128;
const MAX_WIDTH: usize = 128;
const MAX_FLOATS: usize = 65_536;

struct Layer {
    // Store one contiguous row of output weights per input. The inner loop
    // updates independent outputs and can vectorize without reordering sums.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Layer {
    fn pack([weights, bias]: &[Tensor; 2]) -> Result<Self> {
        let mut data = vec![0.; weights.numel()];
        weights
            .f_transpose(0, 1)?
            .f_copy_data(&mut data, weights.numel())?;
        let mut offsets = vec![0.; bias.numel()];
        bias.f_copy_data(&mut offsets, bias.numel())?;
        Ok(Self {
            weights: data,
            bias: offsets,
        })
    }

    fn linear(&self, input: &[f32], out: &mut [f32]) {
        out.copy_from_slice(&self.bias);
        if out.len() == 1 {
            for (&x, &w) in input.iter().zip(&self.weights) {
                out[0] += x * w;
            }
            return;
        }
        for (&x, weights) in input.iter().zip(self.weights.chunks_exact(out.len())) {
            if x != 0. {
                for (y, &w) in out.iter_mut().zip(weights) {
                    *y += x * w;
                }
            }
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

pub(super) struct RowNetwork {
    layers: Vec<Layer>,
}

impl RowNetwork {
    // The artifact loader already validated names, shapes and finite weights.
    pub(super) fn pack(profile: &Profile, net: &Network) -> Result<Option<Self>> {
        if profile.columns.len() > MAX_FEATURES
            || profile.model.width > MAX_WIDTH
            || profile.schema.outputs() > MAX_WIDTH
            || net.weights.iter().map(Tensor::numel).sum::<usize>() > MAX_FLOATS
        {
            return Ok(None);
        }
        let layers = net
            .weights
            .as_chunks::<2>()
            .0
            .iter()
            .map(Layer::pack)
            .collect::<Result<_>>()?;
        Ok(Some(Self { layers }))
    }

    pub(super) fn predict(&self, model: &Predictor, row: &[Option<f32>]) -> Result<Prediction> {
        let profile = &model.profile;
        let mut encoded = [0.; MAX_FEATURES * 2];
        let input = &mut encoded[..2 * profile.columns.len()];
        model.encode(row, input, 1)?;
        let mut hidden = [0.; MAX_WIDTH];
        let mut scratch = [0.; MAX_WIDTH];
        let x = &mut hidden[..profile.model.width];
        self.layers[0].linear(input, x);
        for value in &mut *x {
            *value = silu(*value);
        }
        for layer in self.layers.iter().skip(1).take(profile.model.blocks) {
            let delta = &mut scratch[..x.len()];
            layer.linear(x, delta);
            for (value, &d) in x.iter_mut().zip(delta.iter()) {
                *value += silu(d);
            }
        }
        let logits = &mut scratch[..profile.schema.outputs()];
        self.layers[profile.model.blocks + 1].linear(x, logits);
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite model output, check feature scale and learning rate"
        );
        Ok(metrics::decode(profile, logits))
    }
}
