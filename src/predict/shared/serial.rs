//! One caller owns all scratch. Only the answer and any oversized buffers
//! need heap space. In particular, never materialize dense rows from CSR.
use super::{Inputs, Network, Prediction, Predictor, Profile, Row, ensemble, metrics, scale_mean};
use crate::{
    config::MAX_CLASSES,
    model::row::{Buffer, Features, MAX_COMPACT_INPUTS, Shared},
};
use anyhow::Result;

const INLINE_FIELDS: usize = 32;

/// Wide one-hot blocks need at most one active ID per field. Keep the
/// numeric prefix (including missing flags) in its original column order.
struct RawInput {
    values: Buffer<MAX_COMPACT_INPUTS>,
    active: Option<[usize; INLINE_FIELDS]>,
}

impl RawInput {
    fn new(profile: &Profile) -> Self {
        let width = profile.inputs();
        if width > MAX_COMPACT_INPUTS && (1..=INLINE_FIELDS).contains(&profile.vocabularies.len()) {
            let numeric = profile.numeric_width();
            if numeric <= MAX_COMPACT_INPUTS {
                return Self {
                    values: Buffer::new(numeric),
                    active: Some([0; INLINE_FIELDS]),
                };
            }
        }
        Self {
            values: Buffer::new(width),
            active: None,
        }
    }

    fn encode(&mut self, model: &Predictor, row: Row<'_>, number: usize) -> Result<Features<'_>> {
        let values = self.values.slice();
        // The first row starts zeroed. Subsequent rows must clear flags,
        // missing numbers and any one-hot slots left by the preceding row.
        if number > 1 {
            values.fill(0.);
        }
        let Some(ids) = &mut self.active else {
            model.encode(row, values, number)?;
            return Ok(Features::Dense(values));
        };
        model.encode_numeric(row, values, number)?;
        let mut count = 0;
        for id in model
            .profile
            .category_indices(values.len(), row.categorical.iter().copied())
        {
            ids[count] = id;
            count += 1;
        }
        Ok(Features::Mixed(values, &ids[..count]))
    }
}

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
        let columns = self.net.columns();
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
            ensemble::accumulate_classes(p, &mut self.weights[..p.len()], logits, j);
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
        let mut encoded = RawInput::new(&self.profile);
        let input = encoded.encode(self, row, 1)?;
        score(&mut Scorer::new(&self.net, &self.profile), input)
    }

    pub(in crate::predict) fn serial_rows<'a, T>(
        &self,
        rows: impl ExactSizeIterator<Item = Row<'a>>,
        mut score: impl FnMut(&mut Scorer<'_>, Features<'_>) -> Result<T>,
    ) -> Result<Vec<T>> {
        self.profile.validate_batch(rows.len())?;
        let mut encoded = RawInput::new(&self.profile);
        let mut scorer = Scorer::new(&self.net, &self.profile);
        let mut out = Ok(Vec::with_capacity(rows.len()));
        for (i, row) in rows.enumerate() {
            let input = encoded.encode(self, row, i + 1)?;
            // As in encode_batch, invalid inputs take precedence over a
            // model error, even when it occurs on an earlier row.
            if let Ok(values) = &mut out {
                match score(&mut scorer, input) {
                    Ok(value) => values.push(value),
                    Err(err) => out = Err(err),
                }
            }
        }
        out
    }
}
