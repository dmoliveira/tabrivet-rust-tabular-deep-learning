//! Exact single-feature deletions for one sparse row.

use super::{Classifier, CsrMatrix, Scratch, Shape, product, softmax, sum};
use anyhow::{Result, ensure};

/// Limits for one call to [`Classifier::ablate_row`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AblationBudget {
    /// Logical scratch bytes, excluding callback storage.
    pub bytes: usize,
    /// Weight and bias visits plus one unit per softmax class, counting
    /// every ReLU head weight even when its activation is zero.
    pub work: usize,
}

/// One deletion, with all other input values held fixed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureEffect {
    pub feature: usize,
    pub class: usize,
    /// Original class probability.
    pub baseline: f32,
    /// Class probability without this feature.
    pub masked: f32,
    /// `baseline - masked`: positive when the feature supports this class.
    pub difference: f32,
}

impl Shape {
    /// Checked scratch size and worst-case work for a row with `nonzeros` entries.
    pub fn ablation_cost(self, nonzeros: usize) -> Result<AblationBudget> {
        self.parameter_count()?;
        ensure!(nonzeros <= self.features, "too many nonzeros");
        let pairs = product(nonzeros.saturating_sub(1), size_of::<(u32, f32)>())?;
        let bytes = sum(self.scratch_bytes()?, pairs)?;

        // k entries at baseline and k passes over k-1 entries: k² in total.
        let d = self.embedding_width();
        let projection = product(product(nonzeros, nonzeros)?, d)?;
        let head = match self.hidden() {
            0 => 0,
            h => product(sum(h, 1)?, self.classes)?,
        };
        let per_pass = sum(sum(d, head)?, self.classes)?;
        let work = sum(projection, product(sum(nonzeros, 1)?, per_pass)?)?;
        Ok(AblationBudget { bytes, work })
    }
}

impl Classifier {
    /// Return the original probability of `class` and emit each nonzero
    /// feature's effect in ascending column order. An empty row returns its
    /// bias-only probability without calling `emit`. Stops on the first error.
    ///
    /// Each deletion reruns sparse inference in the same order as
    /// [`Self::predict_proba`]. Work is quadratic in row length; see
    /// [`Shape::ablation_cost`] to preflight both limits.
    ///
    /// ```
    /// use tabrivet::matrix::{CsrMatrix, classifier::{AblationBudget, Classifier}};
    /// # fn explain(model: &Classifier, x: &CsrMatrix) -> anyhow::Result<()> {
    /// let limit = AblationBudget { bytes: 1 << 20, work: 10_000_000 };
    /// let baseline = model.ablate_row(x, 0, 1, limit, |effect| {
    ///     println!("column {}: {:+.4}", effect.feature, effect.difference);
    ///     Ok(())
    /// })?;
    /// println!("P(class 1) = {baseline:.4}");
    /// # Ok(()) }
    /// ```
    pub fn ablate_row(
        &self,
        x: &CsrMatrix,
        row: usize,
        class: usize,
        limit: AblationBudget,
        mut emit: impl FnMut(FeatureEffect) -> Result<()>,
    ) -> Result<f32> {
        ensure!(
            x.shape().1 == self.shape.features,
            "invalid prediction shape"
        );
        ensure!(class < self.shape.classes, "class index out of range");
        let entries = x.row(row)?;
        let AblationBudget { bytes, work } = self.shape.ablation_cost(entries.len())?;
        ensure!(bytes <= limit.bytes, "ablation requires {bytes} bytes");
        ensure!(work <= limit.work, "ablation requires {work} work units");

        let mut scratch = Scratch::new(self.shape)?;
        let mut probability = |input: &[(u32, f32)]| -> Result<f32> {
            self.forward(input.iter().copied(), &mut scratch)?;
            softmax(&mut scratch.output, 0);
            let p = scratch.output[class] as f32;
            ensure!(p.is_finite(), "non-finite probability");
            Ok(p)
        };
        let baseline = probability(entries)?;
        if entries.is_empty() {
            return Ok(baseline);
        }

        // Start without entry 0. Restoring entry i in slot i removes i+1.
        // Subtracting a contribution from a rounded sum can lose cancellation.
        let mut kept = Vec::new();
        kept.try_reserve_exact(entries.len() - 1)?;
        kept.extend_from_slice(&entries[1..]);
        for (i, &entry) in entries.iter().enumerate() {
            let masked = probability(&kept)?;
            emit(FeatureEffect {
                feature: entry.0 as usize,
                class,
                baseline,
                masked,
                difference: baseline - masked,
            })?;
            if let Some(slot) = kept.get_mut(i) {
                *slot = entry;
            }
        }
        Ok(baseline)
    }
}

#[cfg(test)]
mod proof;

#[cfg(test)]
mod tests {
    use super::super::Architecture::{Logistic, Relu};
    use super::*;

    fn check(model: &Classifier, entries: &[(usize, f32)]) -> Result<()> {
        let shape = model.shape();
        let x =
            CsrMatrix::from_triplets(2, shape.features, entries.iter().map(|&(j, v)| (1, j, v)))?;
        let limit = shape.ablation_cost(entries.len())?;
        let full = model.predict_proba(&x, 1024)?;
        for class in 0..shape.classes {
            let expected = full.row(1)?[class];
            let mut count = 0;
            let baseline = model.ablate_row(&x, 1, class, limit, |effect| {
                let feature = entries[count].0;
                count += 1;
                let without = entries
                    .iter()
                    .filter(|&&(j, _)| j != feature)
                    .map(|&(j, v)| (0, j, v));
                let masked = CsrMatrix::from_triplets(1, shape.features, without)?;
                let p = model.predict_proba(&masked, 1024)?.row(0)?[class];
                assert_eq!((effect.feature, effect.class), (feature, class));
                assert_eq!(effect.baseline.to_bits(), expected.to_bits());
                assert_eq!(effect.masked.to_bits(), p.to_bits());
                assert_eq!(effect.difference.to_bits(), (expected - p).to_bits());
                Ok(())
            })?;
            assert_eq!(baseline.to_bits(), expected.to_bits());
            assert_eq!(count, entries.len());
        }
        Ok(())
    }

    #[test]
    fn matches_sparse_inference_through_cancellation_and_relu_crossings() -> Result<()> {
        let shape = Shape {
            features: 4,
            classes: 3,
            architecture: Logistic,
        };
        let logistic = Classifier::from_parameters(
            shape,
            vec![
                1., 0., 0., 0., 0., 0., 1., 0., 0., 1., 0., 0., // inputs
                0., -0.5, 0.25, // bias
            ],
        )?;
        let relu = Classifier::from_parameters(
            Shape {
                architecture: Relu { hidden: 2 },
                ..shape
            },
            vec![
                1., -1., 0., 0., 1., -1., 1., -1., // inputs
                -0.5, 0.5, // hidden bias
                1., 0., -1., -1., 1., 0., // head
                0.25, -0.5, 0., // output bias
            ],
        )?;
        for model in [&logistic, &relu] {
            check(model, &[])?;
            check(model, &[(2, -0.75)])?;
            // Removing column 0 changes (+0.5, -0.5) to (-1.5, +1.5).
            check(model, &[(0, 2.), (3, -1.)])?;
            // The unit contribution disappears even in an f64 accumulator.
            // Deleting the zero-weight column must preserve that ordering.
            check(model, &[(0, 1e30), (1, 2.), (2, 1.), (3, -1e30)])?;
        }
        Ok(())
    }

    #[test]
    fn rejects_nonfinite_masked_logits_before_emitting() -> Result<()> {
        // Bypass the finite checkpoint invariant to exercise the forward guard.
        // Only deleting column 0 activates the corrupt head weight.
        let model = Classifier {
            shape: Shape {
                features: 1,
                classes: 2,
                architecture: Relu { hidden: 1 },
            },
            weights: vec![-2., 1., f32::INFINITY, 0., 0., 0.],
        };
        let x = CsrMatrix::from_triplets(1, 1, [(0, 0, 1.)])?;
        let cost = model.shape().ablation_cost(1)?;
        let error = model
            .ablate_row(&x, 0, 0, cost, |_| panic!("unexpected callback"))
            .unwrap_err();
        assert_eq!(error.to_string(), "non-finite logits");
        Ok(())
    }

    #[test]
    fn preflight_and_early_stop() -> Result<()> {
        let shape = Shape {
            features: 3,
            classes: 2,
            architecture: Relu { hidden: 2 },
        };
        let model = Classifier::from_parameters(shape, vec![0.; shape.parameter_count()?])?;
        let x = CsrMatrix::from_triplets(1, 3, [(0, 0, 1.), (0, 2, 2.)])?;
        let cost = shape.ablation_cost(2)?;
        assert_eq!(
            cost,
            AblationBudget {
                bytes: 40,
                work: 38
            }
        );
        let wide = Shape {
            features: i32::MAX as usize,
            classes: 8,
            architecture: Logistic,
        };
        assert!(wide.ablation_cost(wide.features).is_err());
        let never = |_| panic!("unexpected callback");
        assert!(
            model
                .ablate_row(&x, 0, 0, AblationBudget { bytes: 39, ..cost }, never)
                .is_err()
        );
        assert!(
            model
                .ablate_row(&x, 0, 0, AblationBudget { work: 37, ..cost }, never)
                .is_err()
        );
        assert!(model.ablate_row(&x, 1, 0, cost, never).is_err());
        assert!(model.ablate_row(&x, 0, 2, cost, never).is_err());
        let wrong = CsrMatrix::from_triplets(1, 2, [])?;
        assert!(model.ablate_row(&wrong, 0, 0, cost, never).is_err());
        let mut calls = 0;
        let error = model
            .ablate_row(&x, 0, 0, cost, |_| {
                calls += 1;
                anyhow::bail!("stop")
            })
            .unwrap_err();
        assert_eq!(calls, 1);
        assert_eq!(error.to_string(), "stop");
        Ok(())
    }
}
