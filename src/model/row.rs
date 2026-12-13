//! Inference on frozen float32 weights. The full build uses this kernel
//! for small CPU requests. The inference-only build reuses it across rows.
use crate::{artifact::Verified, data::Profile};
use anyhow::{Result, ensure};

pub(crate) const MAX_FEATURES: usize = 128;
pub(crate) const MAX_WIDTH: usize = 128;
#[cfg(feature = "torch")]
const MAX_FLOATS: usize = 65_536;

struct Layer {
    // Store one contiguous row of output weights per input. The inner loop
    // updates independent outputs and can vectorize without reordering sums.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Layer {
    fn pack([weights, bias]: &[&[u8]; 2]) -> Self {
        let bias: Vec<_> = bias
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let values = weights.as_chunks::<4>().0;
        let inputs = values.len() / bias.len();
        let mut columns = vec![0.; values.len()];
        for (i, row) in values.chunks_exact(inputs).enumerate() {
            for (column, &bytes) in columns.chunks_exact_mut(bias.len()).zip(row) {
                column[i] = f32::from_le_bytes(bytes);
            }
        }
        Self {
            weights: columns,
            bias,
        }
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

pub(crate) struct RowNetwork {
    layers: Vec<Layer>,
}

impl RowNetwork {
    pub fn compact(profile: &Profile) -> bool {
        profile.columns.len() <= MAX_FEATURES
            && profile.model.width <= MAX_WIDTH
            && profile.schema.outputs() <= MAX_WIDTH
    }

    #[cfg(feature = "torch")]
    pub fn cache(state: &Verified<'_>) -> Option<Self> {
        // Bound the extra copy in a process that already has LibTorch weights.
        let bytes: usize = state.groups[0].iter().map(|t| t.len()).sum();
        (Self::compact(&state.header.profile) && bytes <= MAX_FLOATS * 4).then(|| Self::pack(state))
    }

    pub fn pack(state: &Verified<'_>) -> Self {
        // Names, shapes, dtype, finiteness and integrity have already been checked.
        let layers = state.groups[0]
            .as_chunks::<2>()
            .0
            .iter()
            .map(Layer::pack)
            .collect();
        Self { layers }
    }

    pub fn forward(
        &self,
        input: &[f32],
        x: &mut [f32],
        delta: &mut [f32],
        logits: &mut [f32],
    ) -> Result<()> {
        self.layers[0].linear(input, x);
        for value in &mut *x {
            *value = silu(*value);
        }
        let last = self.layers.len() - 1;
        for layer in &self.layers[1..last] {
            layer.linear(x, delta);
            for (value, &d) in x.iter_mut().zip(delta.iter()) {
                *value += silu(d);
            }
        }
        self.layers[last].linear(x, logits);
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite model output, check feature scale and learning rate"
        );
        Ok(())
    }

    #[cfg(any(not(feature = "torch"), test))]
    pub fn score(&self, values: &[f32], rows: usize) -> Result<Vec<f32>> {
        let width = self.layers[0].bias.len();
        let outputs = self.layers[self.layers.len() - 1].bias.len();
        let mut hidden = vec![0.; width];
        let mut delta = vec![0.; width];
        let mut result = vec![0.; outputs * rows];
        for (row, logits) in values
            .chunks_exact(values.len() / rows)
            .zip(result.chunks_exact_mut(outputs))
        {
            self.forward(row, &mut hidden, &mut delta, logits)?;
        }
        Ok(result)
    }

    #[cfg(not(feature = "torch"))]
    pub fn logits(&self, batch: &crate::data::Batch) -> Result<Vec<f32>> {
        self.score(&batch.x, batch.y.len())
    }
}
