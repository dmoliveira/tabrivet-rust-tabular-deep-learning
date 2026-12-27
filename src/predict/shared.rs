//! Training validation and serving use the same member order and decoder.
pub(super) mod serial;

use super::{
    Network, Prediction, Predictor, Profile, Row, data, ensemble, metrics, numeric, row::Inputs,
    storage,
};
use anyhow::{Result, ensure};
use serial::Scorer;
use std::path::Path;

pub(crate) fn predictions(
    net: &Network,
    profile: &Profile,
    inputs: Inputs<'_>,
    member: Option<usize>,
) -> Result<Vec<Prediction>> {
    let members = profile.model.shared_members;
    let first = member.unwrap_or(0);
    ensure!(
        members > 1 && first < members,
        "invalid shared member {first}"
    );
    if net.pool_for(inputs.rows(profile.inputs())).is_some() {
        return batched(net, profile, inputs, member);
    }
    Scorer::new(net, profile).fitted(inputs, |s, row| s.predict(row, member, 1.))
}

// A pool partitions each member over the same contiguous shards. Keep
// this path separate: parallelizing members would reorder the reduction.
fn batched(
    net: &Network,
    profile: &Profile,
    inputs: Inputs<'_>,
    member: Option<usize>,
) -> Result<Vec<Prediction>> {
    let width = profile.schema.outputs();
    let members = profile.model.shared_members;
    let first = net.member_logits(profile, inputs, member.unwrap_or(0))?;
    let mut sums: Vec<_> = first
        .chunks_exact(width)
        .map(|row| metrics::decode(profile, row))
        .collect();
    if member.is_some() {
        return Ok(sums);
    }
    drop(first);
    // The first head owns the result vectors. Reuse one class-sized scratch
    // vector for every remaining row and head, in declared member order.
    let mut scratch = Vec::new();
    for j in 1..members {
        let logits = net.member_logits(profile, inputs, j)?;
        for (sum, row) in sums.iter_mut().zip(logits.chunks_exact(width)) {
            match sum {
                Prediction::Regression { prediction } => {
                    *prediction += profile.target.restore(row[0]);
                }
                Prediction::Classification { probabilities, .. } => {
                    metrics::softmax_into(row, 1., &mut scratch);
                    for (p, q) in probabilities.iter_mut().zip(&scratch) {
                        *p += q;
                    }
                }
                Prediction::Ranking { .. } => unreachable!("shared ranking is unsupported"),
            }
        }
    }
    for prediction in &mut sums {
        ensemble::finish(prediction, members as f64)?;
    }
    Ok(sums)
}

// Only adjust the final mean. Keep the winner, shortlist order and binary
// ranking keys from before this step: a power can round distinct values
// to the same probability. At least one class has positive mass.
pub(crate) fn scale_mean(p: &mut [f64], scale: f64) {
    if scale == 1. {
        return;
    }
    let max = p[metrics::best_class(p)].ln();
    let mut sum = 0.;
    for x in &mut *p {
        *x = ((x.ln() - max) * scale).exp();
        sum += *x;
    }
    for x in p {
        *x /= sum;
    }
}

impl Predictor {
    pub(super) fn shared_means(&self, inputs: Inputs<'_>, scale: f64) -> Result<Vec<Prediction>> {
        let mut values = predictions(&self.net, &self.profile, inputs, None)?;
        if scale != 1. {
            for value in &mut values {
                let Prediction::Classification { probabilities, .. } = value else {
                    unreachable!("temperature requires a classifier")
                };
                scale_mean(probabilities, scale);
            }
        }
        Ok(values)
    }

    pub(super) fn shared_rows<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = Row<'a>>,
        scale: f64,
    ) -> Result<Vec<Prediction>> {
        if self.net.pool_for(rows.len()).is_none() {
            return self.serial_rows(rows, |s, row| s.predict(row, None, scale));
        }
        let inputs = self.encode_batch(rows)?;
        self.shared_means(Inputs::Dense(&inputs), scale)
    }

    fn check_member(&self, member: usize) -> Result<()> {
        let count = self.profile.model.shared_members;
        ensure!(
            count > 1,
            "member selection requires model.shared_members > 1"
        );
        ensure!(member < count, "member must be in 0..{count} (zero-based)");
        Ok(())
    }

    /// Inspect one zero-based member of a jointly trained shared ensemble.
    /// The member uses its own input factors and head. For the combined
    /// prediction use [`Self::predict_mixed_batch`] instead.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// let row = tabrivet::Row::new(&[Some(5.1), Some(3.5), None, Some(0.2)], &[]);
    /// for j in 0..model.profile().model.shared_members {
    ///     println!("{j}: {:?}", model.predict_member_batch(j, &[row])?);
    /// }
    /// println!("mean: {:?}", model.predict_mixed_batch(&[row])?);
    /// # Ok(()) }
    /// ```
    pub fn predict_member_batch(&self, member: usize, rows: &[Row<'_>]) -> Result<Vec<Prediction>> {
        self.profile
            .outputs_in_target_units(self.member_values(member, rows)?)
    }

    /// Inspect a shared member's final readings with one known offset per row.
    pub fn predict_member_with_offsets(
        &self,
        member: usize,
        rows: &[(Row<'_>, f64)],
    ) -> Result<Vec<Prediction>> {
        self.profile
            .offset_batch(rows, |inputs| self.member_values(member, inputs))
    }

    fn member_values(&self, member: usize, rows: &[Row<'_>]) -> Result<Vec<Prediction>> {
        self.check_member(member)?;
        if self.net.pool_for(rows.len()).is_none() {
            return self.serial_rows(rows.iter().copied(), |s, row| {
                s.predict(row, Some(member), 1.)
            });
        }
        let x = self.encode_batch(rows.iter().copied())?;
        predictions(&self.net, &self.profile, Inputs::Dense(&x), Some(member))
    }

    /// Export one zero-based shared member using the same columns and
    /// no-overwrite rule as [`Self::predict_csv`]. Omit labels if desired.
    pub fn predict_member_csv(
        &self,
        member: usize,
        input: &Path,
        output: &Path,
        batch_size: usize,
    ) -> Result<u64> {
        self.check_member(member)?;
        self.shared_csv(input, output, batch_size, Some(member), 1.)
    }

    pub(super) fn shared_csv(
        &self,
        input: &Path,
        output: &Path,
        size: usize,
        member: Option<usize>,
        scale: f64,
    ) -> Result<u64> {
        storage::atomic(output, false, |file| {
            let mut writer = numeric::NumericWriter::new(file, &self.profile.schema)?;
            let rows = data::batches(input, &self.profile, false, size, |batch| {
                let inputs = Inputs::Dense(&batch.x);
                let values = match member {
                    Some(_) => predictions(&self.net, &self.profile, inputs, member)?,
                    None => self.shared_means(inputs, scale)?,
                };
                for (i, value) in values.into_iter().enumerate() {
                    writer.prediction(&self.profile.output(value, batch.initial(i))?)?;
                }
                Ok(())
            })?;
            writer.finish()?;
            Ok(rows)
        })
    }
}
