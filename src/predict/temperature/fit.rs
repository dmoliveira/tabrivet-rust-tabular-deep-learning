//! Convex optimization in inverse temperature. Cache only the label and raw
//! float32 outputs, so each trial sees exactly the same scores in CSV order.
use super::{MAX, MIN, TemperatureFit, metrics};
use anyhow::{Result, ensure};
use std::io::{BufWriter, Read, Seek, Write};
use tempfile::SpooledTempFile;

const BLOCK: usize = 64 << 10;

pub(super) struct Scores {
    file: BufWriter<SpooledTempFile>,
    outputs: usize,
    labels: [bool; 256],
}

impl Scores {
    pub(super) fn new(outputs: usize, limit: usize) -> Self {
        Self {
            file: BufWriter::with_capacity(BLOCK, tempfile::spooled_tempfile(limit)),
            outputs,
            labels: [false; 256],
        }
    }

    pub(super) fn push(&mut self, label: u8, logits: &[f32]) -> Result<()> {
        debug_assert_eq!(logits.len(), self.outputs);
        self.labels[usize::from(label)] = true;
        self.file.write_all(&[label])?;
        for &z in logits {
            self.file.write_all(&z.to_ne_bytes())?;
        }
        Ok(())
    }

    pub(super) fn fit(self, rows: u64) -> Result<(f64, TemperatureFit)> {
        ensure!(
            self.labels.iter().filter(|&&seen| seen).count() >= 2,
            "temperature calibration needs at least two distinct labels"
        );
        let mut file = self.file.into_inner().map_err(|e| e.into_error())?;
        let width = 1 + 4 * self.outputs;
        let bytes = file.stream_position()?;
        ensure!(
            rows.checked_mul(width as u64) == Some(bytes),
            "incomplete temperature scores"
        );
        let spill_bytes = if file.is_rolled() { bytes } else { 0 };
        let mut block = vec![0; BLOCK / width * width];
        let mut logits = vec![0.; self.outputs];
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
                    for (z, &bits) in logits.iter_mut().zip(record[1..].as_chunks::<4>().0) {
                        *z = f32::from_ne_bytes(bits);
                    }
                    result.add(&logits, usize::from(record[0]), beta);
                }
                remaining -= n as u64;
            }
            Ok(result)
        };
        let baseline = evaluate(1.)?;
        let (temperature, loss) = minimize(&baseline, evaluate)?;
        Ok((
            temperature,
            TemperatureFit {
                rows,
                log_loss_before: baseline.loss / rows as f64,
                log_loss_after: loss / rows as f64,
                evaluations,
                spill_bytes,
            },
        ))
    }
}

#[derive(Default)]
struct Objective {
    loss: f64,
    gradient: f64,
    curvature: f64,
}

impl Objective {
    // For gaps d = max(z) - z and beta = 1/T, negative log likelihood is
    // beta*d[y] + log(sum(exp(-beta*d))). Its first two derivatives are
    // d[y] - E[d] and Var(d) under the scaled softmax.
    fn add(&mut self, logits: &[f32], label: usize, beta: f64) {
        let mut binary = [0.; 2];
        let scores = metrics::class_logits(logits, &mut binary);
        let max = f64::from(scores.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let (mut sum, mut first, mut second) = (0., 0., 0.);
        for &z in scores {
            let gap = max - f64::from(z);
            let weight = (-beta * gap).exp();
            sum += weight;
            first += weight * gap;
            second += weight * gap * gap;
        }
        let actual = max - f64::from(scores[label]);
        let mean = first / sum;
        self.loss += beta * actual + sum.ln();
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
) -> Result<(f64, f64)> {
    let mut best = (1., baseline.loss);
    if baseline.gradient == 0. {
        return Ok(best);
    }
    let (mut lo, mut hi, bound) = if baseline.gradient < 0. {
        (1., MAX, MAX)
    } else {
        (MIN, 1., MIN)
    };
    let endpoint = evaluate(bound)?;
    if endpoint.loss < best.1 {
        best = (bound.recip(), endpoint.loss);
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
        if current.loss < best.1 {
            best = (temperature, current.loss);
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
