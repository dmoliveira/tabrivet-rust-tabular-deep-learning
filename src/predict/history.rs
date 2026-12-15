use super::Predictor;
use crate::{Prediction, config::MAX_BATCH_BYTES, data::events, features::SuffixModel, storage};
use anyhow::{Context, Result, ensure};
use std::path::Path;

impl SuffixModel {
    /// Reuse a native predictor's CPU pool for the history stage of a blend.
    /// Both stages run in sequence, so a single set of workers suffices.
    #[cfg(not(feature = "torch"))]
    pub fn with_shared_threads(mut self, model: &Predictor) -> Self {
        self.pool = model.net.pool.clone();
        self
    }

    /// Stream a new predictions CSV from a model built with [`Self::fit_csv`].
    /// Targets are optional. With `None`, only history columns are required.
    /// With `Some((classifier, weight))`, read all the network's inputs
    /// and give the suffix model that share of each prediction. Ordered
    /// categorical columns, target name and class IDs must agree.
    ///
    /// ```no_run
    /// # use tabrivet::{Predictor, features::SuffixModel};
    /// # fn score(net: &Predictor, model: &SuffixModel) -> anyhow::Result<()> {
    /// model.predict_csv("incoming.csv".as_ref(), "scores.csv".as_ref(),
    ///                   100, 512, Some((net, 0.25)))?;
    /// # Ok(()) }
    /// ```
    pub fn predict_csv(
        &self,
        input: &Path,
        output: &Path,
        strength: u32,
        batch_size: usize,
        network: Option<(&Predictor, f64)>,
    ) -> Result<u64> {
        let source = self
            .source()
            .context("CSV prediction needs a CSV-fitted suffix model")?;
        ensure!(strength > 0, "suffix strength must be positive");
        ensure!(
            (1..=65_536).contains(&batch_size) && batch_size * self.states() <= MAX_BATCH_BYTES / 8,
            "expected batch size 1..=65536 with at most 64 MiB of probabilities"
        );
        let profile = network.map(|(model, _)| model.profile());
        let schema = if let Some((model, weight)) = network {
            ensure!(
                (0.0..=1.).contains(&weight),
                "expected suffix weight in [0, 1]"
            );
            model.profile().validate_batch(batch_size)?;
            let s = &model.profile().schema;
            ensure!(
                s.task == source.schema.task
                    && s.classes == source.schema.classes
                    && s.target == source.schema.target
                    && s.categorical == source.schema.categorical,
                "history and classifier need the same target, classes and ordered categorical columns"
            );
            s
        } else {
            &source.schema
        };
        storage::atomic(output, false, |file| {
            let mut writer = csv::Writer::from_writer(file);
            writer.write_record(
                std::iter::once("prediction".to_owned())
                    .chain((0..self.states()).map(|i| format!("probability_{i}"))),
            )?;
            let mut buffer = Vec::new();
            let rows = events::batches(input, schema, profile, batch_size, |histories, batch| {
                if let Some((model, weight)) = network {
                    let mut predictions = model.decode_batch(&model.net.logits(batch)?, 1.);
                    self.blend_batch(histories, strength, weight, &mut predictions)?;
                    for row in predictions {
                        if let Prediction::Classification {
                            prediction,
                            probabilities,
                        } = row
                        {
                            writer.serialize((prediction, probabilities))?;
                        }
                    }
                } else {
                    buffer.resize(histories.len() * self.states(), 0.);
                    self.probabilities_batch_into(histories, strength, &mut buffer)?;
                    for p in buffer.chunks_exact(self.states()) {
                        let best = (1..p.len()).fold(0, |i, j| if p[j] > p[i] { j } else { i });
                        writer.serialize((best, p))?;
                    }
                }
                Ok(())
            })?;
            writer.flush()?;
            Ok(rows)
        })
    }
}
