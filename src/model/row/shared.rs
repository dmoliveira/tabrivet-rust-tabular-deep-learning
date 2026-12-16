//! Score one head at a time. No replicated projection or dense CSR scratch.
use super::{CsrMatrix, Layer, Profile, RowNetwork};
use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
pub(crate) enum Inputs<'a> {
    Dense(&'a [f32]),
    Sparse(&'a CsrMatrix),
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
        let layer = &trunk[0];
        let rows = match inputs {
            Inputs::Dense(values) => values.len() / width,
            Inputs::Sparse(matrix) => matrix.shape().0,
        };
        self.run_layers(rows, &trunk[1..], Some(&heads[member]), |i, x| {
            x.copy_from_slice(&layer.bias);
            let mut add = |j: usize, v: f32| {
                // Match training: multiply the input, not the weight. Folding
                // scales into the matrix can change rounding and overflow.
                let value = v * scales[j];
                if value != 0. {
                    let start = j * x.len();
                    Layer::add(x, value, &layer.weights[start..start + x.len()]);
                }
            };
            match inputs {
                Inputs::Dense(values) => {
                    for (j, &v) in values[i * width..(i + 1) * width].iter().enumerate() {
                        add(j, v);
                    }
                }
                Inputs::Sparse(matrix) => {
                    for &(j, v) in matrix.row(i)? {
                        add(j as usize, v);
                    }
                }
            }
            Ok(())
        })
    }
}
