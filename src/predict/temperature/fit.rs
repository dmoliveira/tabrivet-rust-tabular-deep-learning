//! Convex optimization in inverse temperature. Cache the label and either
//! raw f32 logits or logs of f64 mean probabilities, always in CSV order.
use super::{MAX, MIN, TemperatureFit};
use anyhow::{Result, ensure};
use std::io::{BufWriter, Read, Seek, Write};
use tempfile::SpooledTempFile;

const BLOCK: usize = 64 << 10;

pub(super) struct Scores {
    file: BufWriter<SpooledTempFile>,
    outputs: usize,
    labels: [bool; 256],
    // For shared models, keep the exact unscaled loss before taking logs.
    mean_loss: Option<f64>,
}

impl Scores {
    pub(super) fn new(outputs: usize, limit: usize) -> Self {
        Self {
            file: BufWriter::with_capacity(BLOCK, tempfile::spooled_tempfile(limit)),
            outputs,
            labels: [false; 256],
            mean_loss: None,
        }
    }

    #[cfg(not(feature = "torch"))]
    pub(super) fn means(classes: usize, limit: usize) -> Self {
        Self {
            mean_loss: Some(0.),
            ..Self::new(classes, limit)
        }
    }

    fn label(&mut self, label: u8) -> Result<()> {
        self.labels[usize::from(label)] = true;
        self.file.write_all(&[label])?;
        Ok(())
    }

    pub(super) fn push(&mut self, label: u8, logits: &[f32]) -> Result<()> {
        debug_assert!(self.mean_loss.is_none());
        debug_assert_eq!(logits.len(), self.outputs);
        self.label(label)?;
        for &z in logits {
            self.file.write_all(&z.to_ne_bytes())?;
        }
        Ok(())
    }

    #[cfg(not(feature = "torch"))]
    pub(super) fn push_mean(&mut self, label: u8, p: &[f64]) -> Result<()> {
        debug_assert_eq!(p.len(), self.outputs);
        self.label(label)?;
        *self.mean_loss.as_mut().expect("mean score cache") -=
            p[usize::from(label)].max(1e-15).ln();
        for x in p {
            self.file.write_all(&x.ln().to_ne_bytes())?;
        }
        Ok(())
    }

    pub(super) fn fit(self, rows: u64) -> Result<(f64, TemperatureFit)> {
        ensure!(
            self.labels.iter().filter(|&&seen| seen).count() >= 2,
            "temperature calibration needs at least two distinct labels"
        );
        let mut file = self.file.into_inner().map_err(|e| e.into_error())?;
        let shared = self.mean_loss.is_some();
        let width = 1 + (if shared { 8 } else { 4 }) * self.outputs;
        let bytes = file.stream_position()?;
        ensure!(
            rows.checked_mul(width as u64) == Some(bytes),
            "incomplete temperature scores"
        );
        let spill_bytes = if file.is_rolled() { bytes } else { 0 };
        let mut block = vec![0; BLOCK / width * width];
        // A binary network stores z for [0, z]. A binary mean stores
        // both classes independently so a tiny complement isn't lost.
        let mut logits = vec![0.; self.outputs.max(2)];
        let mut evaluations = 0;
        let mut evaluate = |beta: f64| -> Result<Objective> {
            evaluations += 1;
            file.rewind()?;
            let mut remaining = bytes;
            let mut result = Objective::default();
            while remaining > 0 {
                let n = remaining.min(block.len() as u64) as usize;
                file.read_exact(&mut block[..n])?;
                for record in block[..n].chunks_exact(width) {
                    if shared {
                        for (z, &bits) in logits.iter_mut().zip(record[1..].as_chunks::<8>().0) {
                            *z = f64::from_ne_bytes(bits);
                        }
                    } else {
                        let start = usize::from(self.outputs == 1);
                        for (z, &bits) in logits[start..]
                            .iter_mut()
                            .zip(record[1..].as_chunks::<4>().0)
                        {
                            *z = f64::from(f32::from_ne_bytes(bits));
                        }
                    }
                    result.add(&logits, usize::from(record[0]), beta, shared);
                }
                remaining -= n as u64;
            }
            Ok(result)
        };
        let baseline = evaluate(1.)?;
        let (mut temperature, best) = minimize(&baseline, evaluate)?;
        let before = self.mean_loss.unwrap_or(baseline.loss) / rows as f64;
        let mut after = if shared { best.reported } else { best.loss } / rows as f64;
        // The exported-score floor is not convex. Use it to guard the
        // final choice, never to change a gradient or a probability.
        if shared && (temperature == 1. || after >= before) {
            temperature = 1.;
            after = before;
        }
        Ok((
            temperature,
            TemperatureFit {
                rows,
                log_loss_before: before,
                log_loss_after: after,
                evaluations,
                spill_bytes,
            },
        ))
    }
}

#[derive(Clone, Copy, Default)]
struct Objective {
    loss: f64,
    reported: f64,
    gradient: f64,
    curvature: f64,
}

impl Objective {
    // For gaps d = max(z) - z and beta = 1/T, negative log likelihood is
    // beta*d[y] + log(sum(exp(-beta*d))). Its first two derivatives are
    // d[y] - E[d] and Var(d) under the scaled softmax.
    fn add(&mut self, scores: &[f64], label: usize, beta: f64, shared: bool) {
        // log(0) is -infinity. An unsupported true class has the same
        // reported penalty at every T and contributes no derivative.
        if scores[label] == f64::NEG_INFINITY {
            self.reported -= 1e-15_f64.ln();
            return;
        }
        let best = crate::metrics::best_class(scores);
        let max = scores[best];
        let (mut sum, mut tail, mut first, mut second) = (0., 0., 0., 0.);
        for (i, &z) in scores.iter().enumerate() {
            // Omit exactly one winner, even for ties. Keep the ordinary sum
            // for probabilities and derivatives in their original order.
            if i == best {
                sum += 1.;
                continue;
            }
            if z == f64::NEG_INFINITY {
                continue;
            }
            let gap = max - z;
            let weight = (-beta * gap).exp();
            tail += weight;
            sum += weight;
            first += weight * gap;
            second += weight * gap * gap;
        }
        let actual = max - scores[label];
        let mean = first / sum;
        self.loss += beta * actual + tail.ln_1p();
        if shared {
            self.reported -= ((-beta * actual).exp() / sum).max(1e-15).ln();
        }
        self.gradient += actual - mean;
        self.curvature += (second / sum - mean * mean).max(0.);
    }
}

// Check the endpoint in the direction of descent first. With an interior
// optimum, keep a bracket around the root of the increasing derivative.
// Fall back to bisection when curvature vanishes or Newton leaves the bracket.
fn minimize(
    baseline: &Objective,
    mut evaluate: impl FnMut(f64) -> Result<Objective>,
) -> Result<(f64, Objective)> {
    let mut best = (1., *baseline);
    if baseline.gradient == 0. {
        return Ok(best);
    }
    let (mut lo, mut hi, bound) = if baseline.gradient < 0. {
        (1., MAX, MAX)
    } else {
        (MIN, 1., MIN)
    };
    let endpoint = evaluate(bound)?;
    if endpoint.loss < best.1.loss {
        best = (bound.recip(), endpoint);
    }
    if (bound == MAX && endpoint.gradient <= 0.) || (bound == MIN && endpoint.gradient >= 0.) {
        return Ok(best);
    }
    let mut beta = 1.;
    let mut step = baseline.gradient / baseline.curvature;
    for _ in 0..48 {
        let candidate = beta - step;
        if (candidate - beta).abs() <= 1e-12 * beta {
            break;
        }
        let next = if candidate > lo && candidate < hi {
            candidate
        } else {
            lo.midpoint(hi)
        };
        // Evaluate the same reciprocal that inference recovers from the JSON.
        let temperature = next.recip();
        beta = temperature.recip();
        let current = evaluate(beta)?;
        if current.loss < best.1.loss {
            best = (temperature, current);
        }
        if current.gradient == 0. || hi - lo <= 1e-12 * beta {
            break;
        }
        if current.gradient < 0. {
            lo = beta;
        } else {
            hi = beta;
        }
        step = current.gradient / current.curvature;
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn confident_correct_predictions_can_still_improve_at_lower_temperature() -> Result<()> {
        let mut scores = Scores::new(1, 10);
        scores.push(0, &[-40.])?;
        scores.push(1, &[40.])?;
        let (temperature, fit) = scores.fit(2)?;
        let loss = |t: f64| (-40. / t).exp().ln_1p();
        assert!((fit.log_loss_before / loss(1.) - 1.).abs() < 1e-14);
        assert_eq!(temperature, MIN);
        assert!((fit.log_loss_after / loss(temperature) - 1.).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn known_binary_optimum_and_both_bounds() -> Result<()> {
        // Three positive labels for the same score imply odds 3:1.
        let mut scores = Scores::new(1, 20);
        for y in [1, 0, 1, 1] {
            scores.push(y, &[2.])?;
        }
        let (t, fit) = scores.fit(4)?;
        assert!((t - 2. / 3_f64.ln()).abs() < 1e-7);
        assert!((fit.log_loss_after + 0.75 * 0.75_f64.ln() + 0.25 * 0.25_f64.ln()).abs() < 1e-14);
        assert_eq!(fit.spill_bytes, 0);
        for (z, expected) in [(2., MIN), (-2., MAX), (0., 1.), (-f32::MAX, MAX)] {
            let mut scores = Scores::new(1, 10);
            scores.push(0, &[-z])?;
            scores.push(1, &[z])?;
            let (t, fit) = scores.fit(2)?;
            assert_eq!(t, expected);
            assert!(fit.log_loss_after.is_finite() && fit.log_loss_after <= fit.log_loss_before);
        }
        Ok(())
    }

    #[test]
    fn spilled_multiclass_scores_match_memory_with_class_255_and_a_short_block() -> Result<()> {
        let mut logits = [0.; 256];
        logits[255] = 5.;
        let run = |limit| -> Result<_> {
            let mut scores = Scores::new(256, limit);
            for i in 0..129 {
                scores.push(if i % 3 == 0 { 0 } else { 255 }, &logits)?;
            }
            scores.fit(129)
        };
        let (t, baseline) = run(1 << 20)?;
        let (u, mut disk) = run(1 << 16)?;
        // p(255) = 2/3 iff exp(5 / T) = 2 * 255.
        assert!((t - 5. / 510_f64.ln()).abs() < 1e-6);
        assert_eq!(u, t);
        assert_eq!(disk.spill_bytes, 129 * 1025);
        disk.spill_bytes = 0;
        assert_eq!(disk, baseline);
        Ok(())
    }

    #[cfg(not(feature = "torch"))]
    #[test]
    fn shared_log_means_keep_all_classes_and_ignore_constant_penalties_on_disk() -> Result<()> {
        // Only 0 and 255 have support. Their odds of 9:1 should become 3:1.
        // An impossible label contributes the same penalty at every T.
        let mut p = [0.; 256];
        p[0] = 0.1;
        p[255] = 0.9;
        let run = |limit| -> Result<_> {
            let mut scores = Scores::means(256, limit);
            for label in [255, 0, 255, 255, 1].into_iter().cycle().take(75) {
                scores.push_mean(label, &p)?;
            }
            scores.fit(75)
        };
        let (t, baseline) = run(1 << 20)?;
        let (u, mut disk) = run(BLOCK)?;
        let expected = -(3. * 0.75_f64.ln() + 0.25_f64.ln() + 1e-15_f64.ln()) / 5.;
        assert!((t - 2.).abs() < 1e-6);
        assert!((baseline.log_loss_after - expected).abs() < 1e-12);
        assert_eq!(t, u);
        assert_eq!(disk.spill_bytes, 75 * 2049);
        disk.spill_bytes = 0;
        assert_eq!(disk, baseline);
        Ok(())
    }

    #[cfg(not(feature = "torch"))]
    #[test]
    fn shared_fit_keeps_identity_if_softening_helps_only_below_the_loss_floor() -> Result<()> {
        let mut scores = Scores::means(2, 34);
        scores.push_mean(1, &[1., 1e-300])?;
        scores.push_mean(0, &[0.9, 0.1])?;
        let (t, fit) = scores.fit(2)?;
        assert_eq!(t, 1.);
        assert_eq!(fit.log_loss_before, fit.log_loss_after);
        assert_eq!(fit.spill_bytes, 0);
        Ok(())
    }

    proptest! {
        #[test]
        fn beats_a_direct_probability_grid(
            rows in prop::collection::vec((0u8..3, prop::array::uniform3(-48i8..49)), 1..24)
        ) {
            let mut scores = Scores::new(3, 1024);
            let mut data = Vec::new();
            for (y, raw) in [(0, [0;3]), (1, [0;3])].into_iter().chain(rows) {
                let z = raw.map(|v| f32::from(v) / 8.);
                scores.push(y, &z).unwrap();
                data.push((usize::from(y), z));
            }
            let loss = |t:f64| data.iter().map(|&(y,z)| {
                let w = z.map(|v| (f64::from(v)/t).exp());
                -(w[y] / w.iter().sum::<f64>()).ln()
            }).sum::<f64>() / data.len() as f64;
            let (t, fit) = scores.fit(data.len() as u64).unwrap();
            prop_assert!((MIN..=MAX).contains(&t));
            prop_assert!((fit.log_loss_after - loss(t)).abs() < 1e-12);
            for i in 4..=64 {
                prop_assert!(fit.log_loss_after <= loss(i as f64 / 16.) + 1e-12);
            }
        }
    }
}
