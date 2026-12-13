//! Fixed-size classifier shortlists. Rank raw scores and retain the
//! probabilities from the full distribution, without renormalizing.
use super::{Predictor, Row, data, metrics, storage};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::path::Path;

/// One label in a classifier's ranked output.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ClassScore {
    pub class: usize,
    pub probability: f64,
}

#[derive(Default)]
struct Shortlist {
    order: Vec<usize>,
    weights: Vec<f64>,
    result: Vec<ClassScore>,
}

impl Shortlist {
    fn select(&mut self, logits: &[f32], k: usize) -> &[ClassScore] {
        let mut binary = [0.; 2];
        let scores = metrics::class_logits(logits, &mut binary);
        self.weights.clear();
        let (_, _, sum) = metrics::class_stats(scores, |w| self.weights.push(w));
        self.order.clear();
        self.order.extend(0..scores.len());
        let cmp = |&a: &usize, &b: &usize| metrics::class_order(scores, a, b);
        if k < scores.len() {
            self.order.select_nth_unstable_by(k, cmp);
        }
        self.order[..k].sort_unstable_by(cmp);
        self.result.clear();
        self.result
            .extend(self.order[..k].iter().map(|&class| ClassScore {
                class,
                probability: self.weights[class] / sum,
            }));
        &self.result
    }
}

impl Predictor {
    fn check_classes(&self, k: usize) -> Result<()> {
        let schema = &self.profile.schema;
        ensure!(
            schema.task.is_classification(),
            "class shortlists require a classifier"
        );
        let classes = schema.classes.unwrap_or(2);
        ensure!(
            (1..=classes).contains(&k),
            "top-k must be 1..{classes} for this classifier"
        );
        Ok(())
    }

    /// Return the `k` most likely classes, highest first. Tied logits favor
    /// smaller IDs. The probabilities sum to at most one for a partial list.
    pub fn top_classes(&self, row: Row<'_>, k: usize) -> Result<Vec<ClassScore>> {
        self.check_classes(k)?;
        let inputs = self.encode_batch(std::iter::once(row))?;
        let logits = self.net.score(&inputs, 1)?;
        let mut list = Shortlist::default();
        list.select(&logits, k);
        Ok(list.result)
    }

    /// One ranked shortlist per row, in input order, with a single batched
    /// forward pass. Accepts numeric, categorical and mixed rows.
    pub fn top_classes_batch(&self, rows: &[Row<'_>], k: usize) -> Result<Vec<Vec<ClassScore>>> {
        self.check_classes(k)?;
        let inputs = self.encode_batch(rows.iter().copied())?;
        let logits = self.net.score(&inputs, rows.len())?;
        let mut list = Shortlist::default();
        Ok(logits
            .chunks_exact(self.profile.schema.outputs())
            .map(|row| list.select(row, k).to_vec())
            .collect())
    }

    /// Stream class ID and probability pairs to a new CSV. Rank numbers
    /// in the header start at 1. Input labels are optional.
    pub fn top_classes_csv(
        &self,
        input: &Path,
        output: &Path,
        batch_size: usize,
        k: usize,
    ) -> Result<u64> {
        self.check_classes(k)?;
        storage::atomic(output, false, |file| {
            let mut writer = csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(file);
            writer.write_record(
                (1..=k).flat_map(|i| [format!("class_rank_{i}"), format!("probability_rank_{i}")]),
            )?;
            let mut list = Shortlist::default();
            let rows = data::batches(input, &self.profile, false, batch_size, |batch| {
                let logits = self.net.logits(batch)?;
                for row in logits.chunks_exact(self.profile.schema.outputs()) {
                    writer.serialize(list.select(row, k))?;
                }
                Ok(())
            })?;
            writer.flush()?;
            Ok(rows)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_signed_zero_and_underflow_keep_logit_order() {
        let mut list = Shortlist::default();
        let scores = list.select(&[-1001., -1000., 0., -0., 0.], 4);
        assert_eq!(
            scores.iter().map(|s| s.class).collect::<Vec<_>>(),
            [2, 3, 4, 1]
        );
        assert_eq!(scores[3].probability, 0.);
        assert_eq!(
            list.select(&[-0.], 1),
            [ClassScore {
                class: 0,
                probability: 0.5
            }]
        );
        let first = list.select(&[1., 1., 1.], 2);
        assert_eq!(
            first[1],
            ClassScore {
                class: 1,
                probability: 1. / 3.
            }
        );
    }
}
