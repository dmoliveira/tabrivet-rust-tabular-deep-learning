//! Shared projections in fitted column order. A serial call borrows a
//! single row of scratch, while each parallel shard owns its buffers.
use super::{CsrMatrix, Features, Layer, MAX_WIDTH, Profile, RowNetwork};
use crate::config::MAX_CLASSES;
use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
pub(crate) enum Inputs<'a> {
    Dense(&'a [f32]),
    Sparse(&'a CsrMatrix),
}

impl<'a> Inputs<'a> {
    pub(crate) fn rows(self, columns: usize) -> usize {
        match self {
            Self::Dense(values) => values.len() / columns,
            Self::Sparse(matrix) => matrix.shape().0,
        }
    }

    pub(crate) fn row(self, i: usize, columns: usize) -> Result<Features<'a>> {
        Ok(match self {
            Self::Dense(values) => Features::Dense(&values[i * columns..(i + 1) * columns]),
            Self::Sparse(matrix) => Features::Sparse(matrix.row(i)?),
        })
    }
}

impl Features<'_> {
    fn project(self, layer: &Layer, scales: &[f32], x: &mut [f32]) {
        x.copy_from_slice(&layer.bias);
        let mut add = |j: usize, v: f32| {
            // Multiply the input before the zero check. Folding factors
            // into the weights can change rounding and overflow.
            let value = v * scales[j];
            if value != 0. {
                let start = j * x.len();
                Layer::add(x, value, &layer.weights[start..start + x.len()]);
            }
        };
        match self {
            Self::Dense(values) | Self::Mixed(values, _) => {
                for (j, &v) in values.iter().enumerate() {
                    add(j, v);
                }
                if let Self::Mixed(_, levels) = self {
                    for &j in levels {
                        add(j, 1.);
                    }
                }
            }
            Self::Sparse(pairs) => {
                for &(j, v) in pairs {
                    add(j as usize, v);
                }
            }
        }
    }
}

/// A fixed inline budget, or one allocation for the entire request.
pub(crate) struct Buffer<const N: usize> {
    inline: [f32; N],
    wide: Vec<f32>,
    size: usize,
}

impl<const N: usize> Buffer<N> {
    pub(crate) fn new(size: usize) -> Self {
        Self {
            inline: [0.; N],
            wide: if size > N { vec![0.; size] } else { Vec::new() },
            size,
        }
    }

    pub(crate) fn slice(&mut self) -> &mut [f32] {
        if self.size > N {
            &mut self.wide
        } else {
            &mut self.inline[..self.size]
        }
    }
}

/// Borrowed weights, independent of the caller's scratch storage.
pub(crate) struct SharedLayers<'a> {
    trunk: &'a [Layer],
    heads: &'a [Layer],
    factors: &'a [f32],
    columns: usize,
}

impl<'a> SharedLayers<'a> {
    pub(crate) fn new(net: &'a RowNetwork, profile: &Profile) -> Self {
        let (trunk, heads) = net.layers.split_at(profile.model.blocks + 1);
        Self {
            trunk,
            heads,
            factors: &net.factors,
            columns: profile.inputs(),
        }
    }

    pub(crate) fn forward(
        &self,
        row: Features<'_>,
        member: usize,
        work: &mut [f32],
        logits: &mut [f32],
    ) -> Result<()> {
        let first = &self.trunk[0];
        let (x, delta) = work.split_at_mut(first.bias.len());
        let begin = member * self.columns;
        row.project(first, &self.factors[begin..begin + self.columns], x);
        RowNetwork::residual(&self.trunk[1..], x, delta);
        self.heads[member].output(x, logits)
    }
}

/// Reuse both hidden buffers and the logits across all members and rows.
pub(crate) struct Shared<'a> {
    layers: SharedLayers<'a>,
    work: Buffer<{ 2 * MAX_WIDTH }>,
    logits: [f32; MAX_CLASSES],
}

impl<'a> Shared<'a> {
    pub(crate) fn new(net: &'a RowNetwork, profile: &Profile) -> Self {
        Self {
            layers: SharedLayers::new(net, profile),
            work: Buffer::new(2 * profile.model.width),
            logits: [0.; MAX_CLASSES],
        }
    }

    pub(crate) fn columns(&self) -> usize {
        self.layers.columns
    }

    pub(crate) fn forward(&mut self, row: Features<'_>, member: usize) -> Result<&[f32]> {
        let logits = &mut self.logits[..self.layers.heads[member].bias.len()];
        self.layers
            .forward(row, member, self.work.slice(), logits)?;
        Ok(logits)
    }
}

impl RowNetwork {
    pub(crate) fn member_logits(
        &self,
        profile: &Profile,
        inputs: Inputs<'_>,
        member: usize,
    ) -> Result<Vec<f32>> {
        let members = profile.model.shared_members;
        ensure!(
            members > 1 && member < members,
            "invalid shared member {member}"
        );
        let width = profile.inputs();
        let scales = &self.factors[member * width..(member + 1) * width];
        let (trunk, heads) = self.layers.split_at(profile.model.blocks + 1);
        let rows = inputs.rows(width);
        self.run_layers(rows, &trunk[1..], Some(&heads[member]), |i, x| {
            inputs.row(i, width)?.project(&trunk[0], scales, x);
            Ok(())
        })
    }
}
