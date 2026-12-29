//! Robust normalization for explicitly complete, offline groups.
use super::DenseMatrix;
use anyhow::{Context, Result, ensure};

/// Options for normalizing complete groups of dense rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompleteGroupRobust {
    /// Positive finite multiplier applied to the median absolute deviation.
    pub mad_scale: f64,
    /// Positive finite lower bound for the resulting scale.
    pub scale_floor: f64,
    /// Positive finite symmetric clipping bound.
    pub clip: f64,
    /// Subtract each group's mean after clipping, without clipping again.
    pub recenter: bool,
}

fn required<K>(rows: usize, values: usize) -> Result<usize> {
    let output = values
        .checked_mul(size_of::<f32>())
        .context("dense output size overflow")?;
    let order = rows
        .checked_mul(size_of::<(K, usize)>())
        .context("group index size overflow")?;
    let scratch = rows
        .checked_mul(size_of::<f64>())
        .context("group scratch size overflow")?;
    output
        .checked_add(order)
        .and_then(|n| n.checked_add(scratch))
        .context("complete-group budget overflow")
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        values[middle - 1] / 2. + values[middle] / 2.
    } else {
        values[middle]
    }
}

// Divide before adding so a finite mean does not overflow with large clips.
fn mean(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let (mut sum, mut correction) = (0., 0.);
    for &value in values {
        let term = value / count - correction;
        let next = sum + term;
        correction = (next - sum) - term;
        sum = next;
    }
    sum
}

impl DenseMatrix {
    /// Logical bytes for the output, row index and reusable `f64` scratch.
    ///
    /// Input buffers, vector spare capacity, allocator overhead and stack
    /// space are excluded. The row index uses `size_of::<(K, usize)>()`
    /// bytes per row; scratch uses eight bytes per row.
    pub fn complete_group_robust_bytes<K>(&self, groups: &[K]) -> Result<usize> {
        let (rows, _) = self.shape();
        ensure!(groups.len() == rows, "expected one group key per row");
        required::<K>(rows, self.values.len())
    }

    /// Normalize each column within explicitly complete, offline groups.
    ///
    /// Compute the `f64` median and median absolute deviation for each
    /// group-column, divide by `max(mad * mad_scale, scale_floor)`, and
    /// clip to `[-clip, clip]`. Optional recentering subtracts the mean of
    /// the clipped values; recentered values can exceed the clip bound.
    /// Values are narrowed to `f32` only when writing the output. Without
    /// recentering, a value rounded outside the clip bound is moved one
    /// `f32` step toward zero to keep the requested bound.
    ///
    /// A new row can change every output in its group. Do not use arbitrary
    /// minibatches, mix evaluation folds or normalize a single future row
    /// as though it were a fitted streaming transform. Group keys are used
    /// only for grouping, never as features. Input order is preserved.
    ///
    /// The byte limit covers the output, row index and reusable scratch as
    /// reported by [`Self::complete_group_robust_bytes`]. Insufficient
    /// budgets and invalid inputs return an error without exposing a partial
    /// result. Outputs that cannot be represented as finite `f32` values
    /// also return an error. The input matrix and keys are borrowed and
    /// never changed.
    ///
    /// ```
    /// use tabrivet::matrix::{CompleteGroupRobust, DenseMatrix};
    /// let x = DenseMatrix::from_flat(1, vec![1., 2., 10.])?;
    /// let groups = [7, 7, 7];
    /// let options = CompleteGroupRobust {
    ///     mad_scale: 1., scale_floor: 0.1, clip: 2., recenter: false,
    /// };
    /// let budget = x.complete_group_robust_bytes(&groups)?;
    /// let normalized = x.normalize_complete_groups(&groups, options, budget)?;
    /// assert_eq!(normalized.as_flat(), [-1., 0., 2.]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn normalize_complete_groups<K: Copy + Ord>(
        &self,
        groups: &[K],
        options: CompleteGroupRobust,
        max_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            options.mad_scale.is_finite()
                && options.mad_scale > 0.
                && options.scale_floor.is_finite()
                && options.scale_floor > 0.
                && options.clip.is_finite()
                && options.clip > 0.,
            "expected positive finite group-normalization options"
        );
        ensure!(
            self.values.iter().all(|value| value.is_finite()),
            "non-finite matrix value"
        );
        let bytes = self.complete_group_robust_bytes(groups)?;
        ensure!(
            bytes <= max_bytes,
            "complete-group normalization exceeds budget"
        );
        let (rows, width) = self.shape();
        let mut order = Vec::new();
        order.try_reserve_exact(rows)?;
        order.extend(
            groups
                .iter()
                .copied()
                .enumerate()
                .map(|(row, key)| (key, row)),
        );
        order.sort_unstable();
        let mut scratch = Vec::new();
        scratch.try_reserve_exact(rows)?;
        let mut values = Vec::new();
        values.try_reserve_exact(self.values.len())?;
        values.resize(self.values.len(), 0.);
        let mut start = 0;
        while start < rows {
            let mut end = start + 1;
            while end < rows && order[end].0 == order[start].0 {
                end += 1;
            }
            for column in 0..width {
                scratch.clear();
                scratch.extend(
                    order[start..end]
                        .iter()
                        .map(|&(_, row)| f64::from(self.values[row * width + column])),
                );
                let center = median(&mut scratch);
                for value in &mut scratch {
                    *value = (*value - center).abs();
                }
                let deviation = median(&mut scratch);
                let scale = (deviation * options.mad_scale).max(options.scale_floor);
                scratch.clear();
                scratch.extend(order[start..end].iter().map(|&(_, row)| {
                    ((f64::from(self.values[row * width + column]) - center) / scale)
                        .clamp(-options.clip, options.clip)
                }));
                let shift = if options.recenter { mean(&scratch) } else { 0. };
                ensure!(shift.is_finite(), "group-normalization mean overflow");
                for ((_, row), &value) in order[start..end].iter().zip(&scratch) {
                    let value = value - shift;
                    let mut narrowed = value as f32;
                    ensure!(
                        value.is_finite() && narrowed.is_finite(),
                        "group-normalization output overflow"
                    );
                    if !options.recenter && f64::from(narrowed).abs() > options.clip {
                        narrowed = if narrowed.is_sign_negative() {
                            narrowed.next_up()
                        } else {
                            narrowed.next_down()
                        };
                    }
                    values[row * width + column] = narrowed;
                }
            }
            start = end;
        }
        Ok(Self { values, width })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nonfinite_internal_values_and_size_overflow() -> Result<()> {
        let matrix = DenseMatrix {
            values: vec![f32::NAN],
            width: 1,
        };
        let options = CompleteGroupRobust {
            mad_scale: 1.4826,
            scale_floor: 0.1,
            clip: 2.,
            recenter: true,
        };
        assert!(
            matrix
                .normalize_complete_groups(&[0], options, usize::MAX)
                .is_err()
        );
        assert!(required::<u64>(usize::MAX, 1).is_err());
        assert!(required::<u64>(1, usize::MAX).is_err());
        Ok(())
    }
}
