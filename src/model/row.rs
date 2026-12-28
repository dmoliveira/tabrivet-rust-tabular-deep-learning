//! Inference on frozen float32 weights, with separate scratch space per shard.
use crate::{artifact::Verified, data::Profile, matrix::CsrMatrix};
use anyhow::{Result, ensure};

#[cfg(not(feature = "torch"))]
mod shared;
#[cfg(test)]
mod tests;
#[cfg(not(feature = "torch"))]
pub(crate) use shared::{Buffer, Inputs, Shared, SharedLayers};

pub(crate) const MAX_COMPACT_INPUTS: usize = 256;
pub(crate) const MAX_WIDTH: usize = 128;
#[cfg(feature = "torch")]
const MAX_FLOATS: usize = 65_536;

/// Values for the first projection, always in fitted column order. A
/// mixed row keeps just the active absolute IDs of its one-hot suffix.
#[derive(Clone, Copy)]
pub(crate) enum Features<'a> {
    Dense(&'a [f32]),
    Mixed(&'a [f32], &'a [usize]),
    Sparse(&'a [(u32, f32)]),
}

struct Layer {
    // Store one contiguous row of output weights per input. The inner loop
    // updates independent outputs and can vectorize without reordering sums.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

fn floats(bytes: &[u8]) -> impl ExactSizeIterator<Item = f32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
}

impl Layer {
    fn pack([weights, bias]: &[&[u8]; 2]) -> Self {
        Self::transpose(floats(bias).collect(), floats(weights))
    }

    fn transpose(bias: Vec<f32>, mut values: impl ExactSizeIterator<Item = f32>) -> Self {
        let mut columns = vec![0.; values.len()];
        for i in 0..bias.len() {
            for column in columns.chunks_exact_mut(bias.len()) {
                column[i] = values.next().expect("validated layer shape");
            }
        }
        Self {
            weights: columns,
            bias,
        }
    }

    fn linear(&self, input: &[f32], out: &mut [f32]) {
        if out.len() == 1 {
            out[0] = self.bias[0];
            for (&x, &w) in input.iter().zip(&self.weights) {
                out[0] += x * w;
            }
        } else {
            self.project(input, out);
        }
    }

    fn output(&self, x: &[f32], logits: &mut [f32]) -> Result<()> {
        self.linear(x, logits);
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite model output, check feature scale and learning rate"
        );
        Ok(())
    }

    // Both dense and CSR projections skip zero inputs, even at width one.
    // Adding +0 to a negative-zero bias would otherwise change its sign.
    fn project(&self, input: &[f32], out: &mut [f32]) {
        self.project_mixed(input, std::iter::empty(), out);
    }

    // `input` is a dense prefix. The optional suffix is one-hot, supplied
    // as absolute column indices in ascending order. Both contribute to
    // the same bias-first sum before applying any activation.
    fn project_mixed(&self, input: &[f32], levels: impl Iterator<Item = usize>, out: &mut [f32]) {
        match out.len() {
            16 => return self.dense_fixed::<16>(input, levels, out),
            32 => return self.dense_fixed::<32>(input, levels, out),
            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
            64 => return self.dense_fixed::<64>(input, levels, out),
            _ => {}
        }
        out.copy_from_slice(&self.bias);
        for (&x, weights) in input.iter().zip(self.weights.chunks_exact(out.len())) {
            if x != 0. {
                Self::add(out, x, weights);
            }
        }
        let width = out.len();
        for column in levels {
            let start = column * width;
            Self::add(out, 1., &self.weights[start..start + width]);
        }
    }

    fn sparse(&self, input: &[(u32, f32)], out: &mut [f32]) {
        match out.len() {
            16 => return self.sparse_fixed::<16>(input, out),
            32 => return self.sparse_fixed::<32>(input, out),
            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
            64 => return self.sparse_fixed::<64>(input, out),
            _ => {}
        }
        out.copy_from_slice(&self.bias);
        // CSR guarantees unique columns in ascending order. The nonzero
        // products therefore reach each accumulator in the dense order.
        let width = out.len();
        for &(column, x) in input {
            let start = column as usize * width;
            Self::add(out, x, &self.weights[start..start + width]);
        }
    }

    #[inline]
    fn dense_fixed<const N: usize>(
        &self,
        input: &[f32],
        levels: impl Iterator<Item = usize>,
        out: &mut [f32],
    ) {
        let columns = self.weights.as_chunks::<N>().0;
        let active = input.iter().copied().zip(columns).filter(|(x, _)| *x != 0.);
        self.project_fixed(active.chain(levels.map(|i| (1., &columns[i]))), out);
    }

    #[inline]
    fn sparse_fixed<const N: usize>(&self, input: &[(u32, f32)], out: &mut [f32]) {
        let columns = self.weights.as_chunks::<N>().0;
        let active = input.iter().map(|&(i, x)| (x, &columns[i as usize]));
        self.project_fixed(active, out);
    }

    // Four or eight independent 128-bit vectors can stay in registers.
    // Each dot product still accumulates in ascending column order.
    #[inline]
    fn project_fixed<'a, const N: usize>(
        &self,
        active: impl Iterator<Item = (f32, &'a [f32; N])>,
        out: &mut [f32],
    ) {
        let mut sums: [f32; N] = self
            .bias
            .as_slice()
            .try_into()
            .expect("validated layer width");
        for (x, weights) in active {
            Self::add(&mut sums, x, weights);
        }
        out.copy_from_slice(&sums);
    }

    #[inline]
    fn add(out: &mut [f32], x: f32, weights: &[f32]) {
        for (y, &w) in out.iter_mut().zip(weights) {
            *y += x * w;
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

pub(crate) struct RowNetwork {
    layers: Vec<Layer>,
    factors: Vec<f32>,
    #[cfg(not(feature = "torch"))]
    pub pool: super::Pool,
}

impl RowNetwork {
    pub fn compact(profile: &Profile) -> bool {
        profile.model.shared_members == 1
            && profile.inputs() <= MAX_COMPACT_INPUTS
            && profile.model.width <= MAX_WIDTH
            && profile.schema.outputs() <= MAX_WIDTH
    }

    #[cfg(feature = "torch")]
    pub fn cache(state: &Verified<'_>) -> Option<Self> {
        // Bound the extra copy in a process that already has LibTorch weights.
        let bytes: usize = state.groups[0].iter().map(|t| t.len()).sum();
        (Self::compact(&state.header.profile) && bytes <= MAX_FLOATS * 4).then(|| Self::pack(state))
    }

    /// Pack a CPU model on demand for batch-independent conformal scores.
    /// Only large LibTorch models lack the compact predictor's existing cache.
    #[cfg(feature = "torch")]
    pub fn from_cpu(weights: &[tch::Tensor]) -> Result<Self> {
        let copy = |tensor: &tch::Tensor| -> Result<Vec<f32>> {
            let mut values = vec![0.; tensor.numel()];
            tensor.f_copy_data(&mut values, tensor.numel())?;
            Ok(values)
        };
        let mut layers = Vec::with_capacity(weights.len() / 2);
        for [matrix, bias] in weights.as_chunks::<2>().0 {
            layers.push(Layer::transpose(copy(bias)?, copy(matrix)?.into_iter()));
        }
        Ok(Self {
            layers,
            factors: vec![],
        })
    }

    pub fn pack(state: &Verified<'_>) -> Self {
        Self::pack_group(&state.groups[0])
    }

    pub(crate) fn pack_group(group: &[&[u8]]) -> Self {
        // Names, shapes, dtype, finiteness and integrity have already been checked.
        let (layers, factors) = group.as_chunks::<2>();
        Self {
            layers: layers.iter().map(Layer::pack).collect(),
            factors: factors
                .first()
                .map(|b| floats(b).collect())
                .unwrap_or_default(),
            #[cfg(not(feature = "torch"))]
            pool: None,
        }
    }

    #[cfg(all(feature = "train", not(feature = "torch")))]
    pub fn from_weights(weights: &[super::Tensor], pool: super::Pool) -> Self {
        let (layers, factors) = weights.as_chunks::<2>();
        let layers = layers
            .iter()
            .map(|[w, b]| Layer::transpose(b.clone(), w.iter().copied()))
            .collect();
        Self {
            layers,
            factors: factors.first().cloned().unwrap_or_default(),
            pool,
        }
    }

    pub fn forward(
        &self,
        input: &[f32],
        x: &mut [f32],
        delta: &mut [f32],
        logits: &mut [f32],
    ) -> Result<()> {
        self.forward_mixed(input, std::iter::empty(), x, delta, logits)
    }

    pub(crate) fn forward_mixed(
        &self,
        input: &[f32],
        levels: impl Iterator<Item = usize>,
        x: &mut [f32],
        delta: &mut [f32],
        logits: &mut [f32],
    ) -> Result<()> {
        self.require_single()?;
        self.layers[0].project_mixed(input, levels, x);
        Self::residual(&self.layers[1..self.layers.len() - 1], x, delta);
        self.layers[self.layers.len() - 1].output(x, logits)
    }

    pub(crate) fn forward_sparse(
        &self,
        input: &[(u32, f32)],
        x: &mut [f32],
        delta: &mut [f32],
        logits: &mut [f32],
    ) -> Result<()> {
        self.require_single()?;
        self.layers[0].sparse(input, x);
        Self::residual(&self.layers[1..self.layers.len() - 1], x, delta);
        self.layers[self.layers.len() - 1].output(x, logits)
    }

    pub(crate) fn output(&self, x: &[f32], logits: &mut [f32]) -> Result<()> {
        self.require_single()?;
        self.layers[self.layers.len() - 1].output(x, logits)
    }

    fn require_single(&self) -> Result<()> {
        ensure!(
            self.factors.is_empty(),
            "this operation needs one set of logits or embeddings; use predict or evaluate for a shared ensemble"
        );
        Ok(())
    }

    fn residual(blocks: &[Layer], x: &mut [f32], delta: &mut [f32]) {
        for value in &mut *x {
            *value = silu(*value);
        }
        for layer in blocks {
            layer.linear(x, delta);
            for (value, &d) in x.iter_mut().zip(delta.iter()) {
                *value += silu(d);
            }
        }
    }

    pub fn score(&self, values: &[f32], rows: usize) -> Result<Vec<f32>> {
        self.dense(values, rows, false)
    }

    #[cfg(not(feature = "torch"))]
    pub fn embed(&self, values: &[f32], rows: usize) -> Result<Vec<f32>> {
        self.dense(values, rows, true)
    }

    fn dense(&self, values: &[f32], rows: usize, embed: bool) -> Result<Vec<f32>> {
        let inputs = values.len() / rows;
        self.run(rows, embed, |i, x| {
            self.layers[0].project(&values[i * inputs..(i + 1) * inputs], x);
            Ok(())
        })
    }

    pub fn sparse(&self, inputs: &CsrMatrix, embed: bool) -> Result<Vec<f32>> {
        self.run(inputs.shape().0, embed, |i, x| {
            self.layers[0].sparse(inputs.row(i)?, x);
            Ok(())
        })
    }

    #[cfg(not(feature = "torch"))]
    pub fn score_embeddings(&self, vectors: &crate::Embeddings) -> Result<Vec<f32>> {
        let outputs = self.layers.last().unwrap().bias.len();
        self.collect(vectors.shape().0, outputs, |base, out| {
            for (x, dst) in vectors.rows().skip(base).zip(out.chunks_exact_mut(outputs)) {
                self.output(x, dst)?;
            }
            Ok(())
        })
    }

    fn run(
        &self,
        rows: usize,
        embed: bool,
        project: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<Vec<f32>> {
        self.require_single()?;
        let last = self.layers.len() - 1;
        self.run_layers(
            rows,
            &self.layers[1..last],
            (!embed).then_some(&self.layers[last]),
            project,
        )
    }

    fn run_layers(
        &self,
        rows: usize,
        blocks: &[Layer],
        head: Option<&Layer>,
        project: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<Vec<f32>> {
        let width = self.layers[0].bias.len();
        let outputs = head.map_or(width, |layer| layer.bias.len());
        self.collect(rows, outputs, |base, out| {
            let mut hidden = vec![0.; if head.is_none() { 0 } else { width }];
            let mut delta = vec![0.; width];
            for (i, dst) in out.chunks_exact_mut(outputs).enumerate() {
                let x = if head.is_none() {
                    &mut *dst
                } else {
                    &mut hidden[..]
                };
                project(base + i, x)?;
                Self::residual(blocks, x, &mut delta);
                if let Some(layer) = head {
                    layer.output(&hidden, dst)?;
                } else {
                    ensure!(
                        dst.iter().all(|x| x.is_finite()),
                        "non-finite row embedding"
                    );
                }
            }
            Ok(())
        })
    }

    #[cfg(not(feature = "torch"))]
    pub(crate) fn pool_for(&self, rows: usize) -> Option<&rayon::ThreadPool> {
        self.pool.as_deref().filter(|_| rows >= 64)
    }

    fn collect(
        &self,
        rows: usize,
        outputs: usize,
        process: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<Vec<f32>> {
        let mut result = vec![0.; outputs * rows];
        #[cfg(not(feature = "torch"))]
        if let Some(pool) = self.pool_for(rows) {
            use rayon::prelude::*;
            let size = super::shard(rows, pool.current_num_threads(), 0)
                .len()
                .max(32);
            pool.install(|| {
                result
                    .par_chunks_mut(size * outputs)
                    .enumerate()
                    .try_for_each(|(i, out)| process(i * size, out))
            })?;
            return Ok(result);
        }
        process(0, &mut result)?;
        Ok(result)
    }

    #[cfg(not(feature = "torch"))]
    pub fn logits(&self, batch: &crate::data::Batch) -> Result<Vec<f32>> {
        self.score(&batch.x, batch.y.len())
    }
}
