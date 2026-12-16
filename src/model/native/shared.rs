//! One activation tape per shard, independent of the number of members.
use super::{
    Batch, Pass, Profile, Tensor, TrainingStep, Worker, loss_gradient, matrix, matrix_mut,
};
use anyhow::Result;
use ndarray::linalg::general_mat_mul;
use std::ops::Range;

impl Worker {
    pub(super) fn shared(
        &mut self,
        profile: &Profile,
        batch: &Batch,
        rows: Range<usize>,
        step: TrainingStep,
        divisor: f64,
        (layers, factors): (&[[Tensor; 2]], &[f32]),
    ) -> Result<()> {
        let inputs = profile.inputs();
        let x = &batch.x[rows.start * inputs..rows.end * inputs];
        let labels = &batch.y[rows.clone()];
        let step = step.shard(rows.clone());
        let total = divisor * profile.model.shared_members as f64;
        let mut scaled = std::mem::take(&mut self.scaled);
        scaled.resize(x.len(), 0.);
        self.loss = 0.;
        for (member, scales) in factors.chunks_exact(inputs).enumerate() {
            for (dest, row) in scaled.chunks_exact_mut(inputs).zip(x.chunks_exact(inputs)) {
                for ((dst, &v), &r) in dest.iter_mut().zip(row).zip(scales) {
                    *dst = v * r;
                }
            }
            let pass = Pass { layers, member };
            // Flatten [member, physical row, unit] within each layer's
            // dropout stream. Each pass is bounded by 2^24 activations;
            // even 32 members fit the layer's 2^32 word address space.
            let first = member * batch.y.len() + rows.start;
            self.forward(pass, &scaled, rows.len(), first, step);
            self.loss += loss_gradient(profile, labels, &mut self.delta, total, step)?;
            self.backprop(pass, &scaled, rows.len());

            // Backprop leaves dL/d(preactivation) at the input projection.
            // dL/dr = sum_rows x * (delta W). Reuse the incoming buffer.
            self.incoming.resize(x.len(), 0.);
            general_mat_mul(
                1.,
                &matrix(&self.delta, rows.len()),
                &matrix(&layers[0][0], profile.model.width),
                0.,
                &mut matrix_mut(&mut self.incoming, rows.len()),
            );
            let factors = self.gradients.last_mut().expect("input factor gradients");
            let grad = &mut factors[member * inputs..(member + 1) * inputs];
            grad.fill(0.);
            for (input, dx) in x
                .chunks_exact(inputs)
                .zip(self.incoming.chunks_exact(inputs))
            {
                for ((v, &a), &b) in grad.iter_mut().zip(input).zip(dx) {
                    *v += a * b;
                }
            }
        }
        self.scaled = scaled;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Schema, Task,
        config::{Model, Training},
        data::Scale,
        model::{Trainer, row::Inputs},
    };

    fn profile() -> Profile {
        let scale = Scale { mean: 0., std: 1. };
        Profile {
            schema: Schema::new(Task::Binary, "label", vec!["x".into()]),
            columns: vec![scale],
            target: scale,
            vocabularies: vec![],
            piecewise_edges: vec![],
            model: Model {
                width: 3,
                blocks: 1,
                shared_members: 3,
            },
        }
    }

    #[test]
    fn initialization_reproduces_different_sign_patterns_for_each_head() -> Result<()> {
        let mut p = profile();
        p.schema.features = (0..16).map(|i| format!("x{i}")).collect();
        p.columns.resize(16, p.columns[0]);
        let first = Trainer::new(&p, 42, 1)?;
        assert_eq!(first.weights, Trainer::new(&p, 42, 2)?.weights);
        let factors = first.weights.last().unwrap();
        assert_ne!(factors, Trainer::new(&p, 43, 1)?.weights.last().unwrap());
        for (i, row) in factors.chunks_exact(p.inputs()).enumerate() {
            assert!(row.contains(&-1.) && row.contains(&1.));
            assert!(
                factors
                    .chunks_exact(p.inputs())
                    .take(i)
                    .all(|prior| prior != row)
            );
        }
        Ok(())
    }

    #[test]
    fn weighted_member_losses_and_every_derivative_match_independent_differences() -> Result<()> {
        let p = profile();
        let batch = Batch {
            x: vec![1., 0., -0.6, 0., 0., 1., 0.5, 0.],
            y: vec![0., 1., 0., 1.],
            weights: vec![2., 1., 4., 0.],
            ..Default::default()
        };
        let settings = Training {
            class_weights: Some(vec![0.5, 3.]),
            weight_column: Some("weight".into()),
            label_smoothing: 0.2,
            ..Default::default()
        };
        let step = TrainingStep::for_batch(&settings, 0, None, &batch)?.unwrap();
        let mut net = Trainer::new(&p, 12, 1)?;
        let actual = net.backward(&p, &batch, step)?.value()?;
        let gradients = net.workers[0].gradients.clone();
        assert_eq!(
            gradients.iter().map(Vec::len).sum::<usize>(),
            p.parameter_count()
        );
        assert!(net.weights.last().unwrap().iter().all(|r| r.abs() == 1.));

        // Use the packed inference kernel and independent smoothed binary
        // cross-entropy. Combined row/class weights are 1, 3, 2 and 0.
        let objective = |net: &Trainer| -> Result<f64> {
            let scorer = net.scorer();
            let mut total = 0.;
            for j in 0..3 {
                let scores = scorer.member_logits(&p, Inputs::Dense(&batch.x), j)?;
                for ((z, weight), y) in scores
                    .into_iter()
                    .zip([1., 3., 2., 0.])
                    .zip([0.1, 0.9, 0.1, 0.9])
                {
                    let z = f64::from(z);
                    total += weight * (z.exp().ln_1p() - y * z);
                }
            }
            Ok(total / 18.)
        };
        assert!((actual - objective(&net)?).abs() < 1e-6);
        for (i, tensor) in gradients.iter().enumerate() {
            for (j, &grad) in tensor.iter().enumerate() {
                let saved = net.weights[i][j];
                net.weights[i][j] = saved + 0.001;
                let plus = objective(&net)?;
                net.weights[i][j] = saved - 0.001;
                let minus = objective(&net)?;
                net.weights[i][j] = saved;
                let estimate = (plus - minus) / 0.002;
                assert!(
                    (estimate - f64::from(grad)).abs() < 0.0002,
                    "tensor {i} value {j}: {estimate} vs {grad}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn identical_members_receive_distinct_repeatable_dropout_slots() -> Result<()> {
        let mut p = profile();
        p.model.blocks = 0;
        let mut net = Trainer::new(&p, 42, 1)?;
        for values in &mut net.weights {
            values.fill(1.);
        }
        let batch = Batch {
            x: [1., 0.].repeat(19),
            y: vec![0.; 19],
            ..Default::default()
        };
        let settings = Training {
            dropout: 0.5,
            ..Training::default()
        };
        let step = TrainingStep::new(&settings, 14, None);
        let mut mask = step.mask(0, 0).unwrap();
        let h = 2. / (1. + (-2_f32).exp());
        let mut loss = 0.;
        for _ in 0..3 * 19 {
            let z = 1. + mask.by_ref().take(3).map(|m| m * h).sum::<f32>();
            loss += f64::from(z).exp().ln_1p();
        }
        let first = net.backward(&p, &batch, step)?.value()?;
        assert!((first - loss / 57.).abs() < 1e-6);
        let g = net.workers[0].gradients.clone();
        assert_eq!(net.backward(&p, &batch, step)?.value()?, first);
        assert_eq!(g, net.workers[0].gradients);
        assert_ne!(g[2], g[4]);
        Ok(())
    }
}
