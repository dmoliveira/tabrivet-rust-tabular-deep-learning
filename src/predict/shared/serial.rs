//! One caller owns all scratch. Only the answer and any oversized buffers
//! need heap space. In particular, never materialize dense rows from CSR.
use super::{Inputs, Network, Prediction, Predictor, Profile, Row, ensemble, metrics, scale_mean};
use crate::{
    config::MAX_CLASSES,
    model::row::{Buffer, Features, MAX_COMPACT_INPUTS, Shared},
};
use anyhow::Result;

pub(in crate::predict) struct Scorer<'a> {
    profile: &'a Profile,
    net: Shared<'a>,
    weights: [f64; MAX_CLASSES],
}

impl<'a> Scorer<'a> {
    pub(in crate::predict) fn new(net: &'a Network, profile: &'a Profile) -> Self {
        Self {
            profile,
            net: Shared::new(net, profile),
            weights: [0.; MAX_CLASSES],
        }
    }

    pub(in crate::predict) fn fitted<T>(
        &mut self,
        inputs: Inputs<'_>,
        mut score: impl FnMut(&mut Self, Features<'_>) -> Result<T>,
    ) -> Result<Vec<T>> {
        let columns = self.net.columns;
        let rows = inputs.rows(columns);
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            out.push(score(self, inputs.row(i, columns)?)?);
        }
        Ok(out)
    }

    /// Full predictions accumulate into the returned vector. Shortlists
    /// supply a reusable slice instead. Both select on the unscaled mean.
    pub(in crate::predict) fn classes(
        &mut self,
        row: Features<'_>,
        p: &mut [f64],
    ) -> Result<usize> {
        let members = self.profile.model.shared_members;
        for j in 0..members {
            let logits = self.net.forward(row, j)?;
            let weights = &mut self.weights[..p.len()];
            let mut dest = weights.iter_mut();
            let (_, _, sum) = metrics::class_stats(logits, 1., |w| {
                *dest.next().expect("one weight per class") = w;
            });
            for (value, &w) in p.iter_mut().zip(weights.iter()) {
                let q = w / sum;
                if j == 0 {
                    *value = q;
                } else {
                    *value += q;
                }
            }
        }
        ensemble::finish_class(p, members as f64)
    }

    pub(in crate::predict) fn predict(
        &mut self,
        row: Features<'_>,
        member: Option<usize>,
        scale: f64,
    ) -> Result<Prediction> {
        if let Some(j) = member {
            return Ok(metrics::decode(self.profile, self.net.forward(row, j)?));
        }
        if self.profile.schema.task.is_classification() {
            let mut probabilities = vec![0.; self.profile.schema.classes.unwrap_or(2)];
            let prediction = self.classes(row, &mut probabilities)?;
            scale_mean(&mut probabilities, scale);
            return Ok(Prediction::Classification {
                prediction,
                probabilities,
            });
        }
        // Restore before adding. Initializing from member zero also
        // preserves the sign of an all-negative-zero result.
        let target = self.profile.target;
        let members = self.profile.model.shared_members;
        let mut prediction = target.restore(self.net.forward(row, 0)?[0]);
        for j in 1..members {
            prediction += target.restore(self.net.forward(row, j)?[0]);
        }
        let mut answer = Prediction::Regression { prediction };
        ensemble::finish(&mut answer, members as f64)?;
        Ok(answer)
    }
}

impl Predictor {
    pub(in crate::predict) fn shared_one<T>(
        &self,
        row: Row<'_>,
        score: impl FnOnce(&mut Scorer<'_>, Features<'_>) -> Result<T>,
    ) -> Result<T> {
        self.profile.validate_batch(1)?;
        let mut encoded = Buffer::<MAX_COMPACT_INPUTS>::new(self.profile.inputs());
        let input = encoded.slice();
        self.encode(row, input, 1)?;
        score(
            &mut Scorer::new(&self.net, &self.profile),
            Features::Dense(input),
        )
    }

    pub(in crate::predict) fn serial_rows<'a, T>(
        &self,
        rows: impl ExactSizeIterator<Item = Row<'a>>,
        mut score: impl FnMut(&mut Scorer<'_>, Features<'_>) -> Result<T>,
    ) -> Result<Vec<T>> {
        self.profile.validate_batch(rows.len())?;
        let mut encoded = Buffer::<MAX_COMPACT_INPUTS>::new(self.profile.inputs());
        let input = encoded.slice();
        let mut scorer = Scorer::new(&self.net, &self.profile);
        let mut out = Ok(Vec::with_capacity(rows.len()));
        for (i, row) in rows.enumerate() {
            // Missing flags and one-hot slots are written only when set.
            input.fill(0.);
            self.encode(row, input, i + 1)?;
            // As in encode_batch, invalid inputs take precedence over a
            // model error, even when it occurs on an earlier row.
            if let Ok(values) = &mut out {
                match score(&mut scorer, Features::Dense(input)) {
                    Ok(value) => values.push(value),
                    Err(err) => out = Err(err),
                }
            }
        }
        out
    }
}
