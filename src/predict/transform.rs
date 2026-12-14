use super::{Predictor, Row};
use crate::{data, matrix::DenseMatrix, metrics::Prediction, storage};
use anyhow::{Result, ensure};
use std::path::Path;

impl Predictor {
    /// Apply fitted preprocessing to a nonempty batch without running the network.
    /// Rows contain normalized values, missing flags, then categorical one-hot blocks.
    pub fn transform_batch(&self, rows: &[Row<'_>]) -> Result<DenseMatrix> {
        DenseMatrix::from_flat(
            self.profile.inputs(),
            self.encode_batch(rows.iter().copied())?,
        )
    }

    /// Score inputs already encoded with this model's fitted preprocessing.
    /// The caller must ensure identical feature order, scales and category IDs.
    /// Matching width alone is insufficient; prefer [`Self::transform_batch`].
    pub fn predict_transformed(&self, inputs: &DenseMatrix) -> Result<Vec<Prediction>> {
        let (rows, width) = inputs.shape();
        ensure!(
            width == self.profile.inputs(),
            "expected transformed width {}, got {width}",
            self.profile.inputs()
        );
        self.profile.validate_batch(rows)?;
        let logits = self.net.score(inputs.as_flat(), rows)?;
        Ok(self.decode_batch(&logits, 1.))
    }

    /// Stream pre-network float32 features in input order to a new CSV, without labels.
    /// Publish the file only after all batches succeed.
    pub fn transform_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        let schema = &self.profile.schema;
        let width = self.profile.inputs();
        storage::atomic(output, false, |file| {
            let mut writer = csv::Writer::from_writer(file);
            let values = schema.features.iter().map(|name| format!("value_{name}"));
            let flags = schema.features.iter().map(|name| format!("missing_{name}"));
            let categories = schema
                .categorical
                .iter()
                .zip(&self.profile.vocabularies)
                .flat_map(|(name, vocab)| {
                    (0..vocab.width).map(move |id| format!("category_{id}_{name}"))
                });
            writer.write_record(values.chain(flags).chain(categories))?;
            let rows = data::batches(input, &self.profile, false, batch_size, |batch| {
                for row in batch.x.chunks_exact(width) {
                    writer.serialize(row)?;
                }
                Ok(())
            })?;
            writer.flush()?;
            Ok(rows)
        })
    }
}
