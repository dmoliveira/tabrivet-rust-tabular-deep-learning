use super::{Kernel, Predictor, Row};
use crate::{
    Embeddings,
    config::MAX_BATCH_BYTES,
    data,
    matrix::{CsrBuilder, CsrMatrix, DenseMatrix},
    metrics::Prediction,
    storage,
};
use anyhow::{Context, Result, ensure};
use std::path::Path;

impl Predictor {
    /// Apply fitted preprocessing to a nonempty batch without running the network.
    /// Rows contain standardized values or ramps, missing flags, then categorical
    /// one-hot blocks. See [`data::Profile::numeric_inputs`] for the fitted positions.
    pub fn transform_batch(&self, rows: &[Row<'_>]) -> Result<DenseMatrix> {
        DenseMatrix::from_flat(
            self.profile.inputs(),
            self.encode_batch(rows.iter().copied())?,
        )
    }

    /// Apply the same fitted preprocessing as [`Self::transform_batch`],
    /// writing only nonzeros directly into compressed sparse rows (CSR).
    /// A missing number sets a flag. A scalar at its mean or a ramp at
    /// its lower endpoint contributes no entry. An unseen category or
    /// bucket contributes no entry, unlike a missing one.
    ///
    /// `max_bytes` bounds the pairs and offsets, excluding spare capacity.
    /// A batch must also fit the 64 MiB CSR and activation limits separately.
    /// It need not fit as a dense matrix.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// use tabrivet::Row;
    /// let books = [
    ///     Row::new(&[], &[Some("Ada"), Some("science"), Some("print")]),
    ///     Row::new(&[], &[Some("Ada"), Some("science"), None]),
    /// ];
    /// let x = model.transform_sparse(&books, 1024)?;
    /// println!("{:?}", x.summary());
    /// let scores = model.predict_sparse(&x)?;
    /// let vectors = model.embed_sparse(&x)?;
    /// assert_eq!(vectors.shape().0, scores.len());
    /// # Ok(()) }
    /// ```
    pub fn transform_sparse(&self, rows: &[Row<'_>], max_bytes: usize) -> Result<CsrMatrix> {
        let p = &self.profile;
        p.model.validate_activations(&p.schema, rows.len())?;
        let mut csr = CsrBuilder::new(p.inputs(), max_bytes.min(MAX_BATCH_BYTES))?;
        let flag_start = p.value_width();
        let category_start = flag_start + p.columns.len();
        for (i, row) in rows.iter().enumerate() {
            row.validate(p, i + 1)?;
            // Emit the three blocks in channel order, without sorting or
            // allocating a temporary one-hot vector for each row.
            let values = p
                .expanded_values(row.numeric.iter().copied())
                .enumerate()
                .map(|(j, v)| v.map(|x| (j, x)));
            let flags = row
                .numeric
                .iter()
                .enumerate()
                .filter_map(|(j, v)| v.is_none().then_some(Ok((flag_start + j, 1.))));
            let levels = p
                .category_indices(category_start, row.categorical.iter().copied())
                .map(|j| Ok((j, 1.)));
            csr.try_push_row(values.chain(flags).chain(levels))?;
        }
        csr.finish()
    }

    fn check_width(&self, width: usize) -> Result<()> {
        ensure!(
            width == self.profile.inputs(),
            "expected transformed width {}, got {width}",
            self.profile.inputs()
        );
        Ok(())
    }

    /// Score inputs already encoded with this model's fitted preprocessing.
    /// The caller must ensure identical feature order, scales, knots and category IDs.
    /// Matching width alone is insufficient; prefer [`Self::transform_batch`].
    pub fn predict_transformed(&self, inputs: &DenseMatrix) -> Result<Vec<Prediction>> {
        self.profile
            .outputs_in_target_units(self.predict_transformed_at(inputs, 1.)?)
    }

    pub(super) fn predict_transformed_at(
        &self,
        inputs: &DenseMatrix,
        scale: f64,
    ) -> Result<Vec<Prediction>> {
        let rows = self.check_transformed(inputs)?;
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            return self.shared_means(super::row::Inputs::Dense(inputs.as_flat()), scale);
        }
        let logits = self.net.score(inputs.as_flat(), rows)?;
        Ok(self.decode_batch(&logits, scale))
    }

    pub(super) fn check_transformed(&self, inputs: &DenseMatrix) -> Result<usize> {
        let (rows, width) = inputs.shape();
        self.check_width(width)?;
        self.profile.validate_batch(rows)?;
        Ok(rows)
    }

    /// Extract last-hidden-layer vectors from the same fitted inputs as
    /// [`Self::predict_transformed`], preserving row order.
    pub fn embed_transformed(&self, inputs: &DenseMatrix) -> Result<Embeddings> {
        self.require_single()?;
        let rows = self.check_transformed(inputs)?;
        Embeddings::from_flat(
            self.profile.model.width,
            self.net.embed(inputs.as_flat(), rows)?,
        )
    }

    /// Score a fitted CSR batch on CPU without expanding it. Omitted cells
    /// mean zero **after** preprocessing, not missing measurements. Use
    /// [`Self::transform_sparse`] or supply exactly the model's channel order,
    /// scales, knots, missing flags and category IDs. Width alone cannot verify them.
    ///
    /// The packed Rust kernel visits stored columns in ascending order.
    /// With `torch`, load on CPU; larger models pack weights per call
    /// unless another caller already holds the packed model.
    pub fn predict_sparse(&self, inputs: &CsrMatrix) -> Result<Vec<Prediction>> {
        self.profile
            .outputs_in_target_units(self.predict_sparse_at(inputs, 1.)?)
    }

    pub(super) fn predict_sparse_at(
        &self,
        inputs: &CsrMatrix,
        scale: f64,
    ) -> Result<Vec<Prediction>> {
        #[cfg(not(feature = "torch"))]
        if self.profile.model.shared_members > 1 {
            self.check_sparse(inputs)?;
            return self.shared_means(super::row::Inputs::Sparse(inputs), scale);
        }
        let logits = self.run_sparse(inputs, false)?;
        Ok(self.decode_batch(&logits, scale))
    }

    /// Extract last-hidden-layer vectors on CPU from the fitted CSR inputs
    /// described in [`Self::predict_sparse`]. The embeddings are dense.
    pub fn embed_sparse(&self, inputs: &CsrMatrix) -> Result<Embeddings> {
        Embeddings::from_flat(self.profile.model.width, self.run_sparse(inputs, true)?)
    }

    pub(super) fn run_sparse(&self, inputs: &CsrMatrix, embed: bool) -> Result<Vec<f32>> {
        self.check_sparse(inputs)?;
        Kernel::new(self)?
            .cpu()
            .context("sparse inputs require a CPU predictor")?
            .sparse(inputs, embed)
    }

    pub(super) fn check_sparse(&self, inputs: &CsrMatrix) -> Result<usize> {
        let (rows, width) = inputs.shape();
        self.check_width(width)?;
        let p = &self.profile;
        p.model.validate_activations(&p.schema, rows)?;
        ensure!(
            inputs.summary().sparse_bytes <= MAX_BATCH_BYTES,
            "sparse batch exceeds 64 MiB, reduce batch_size"
        );
        Ok(rows)
    }

    /// Stream pre-network float32 features in input order to a new CSV, without labels.
    /// Publish the file only after all batches succeed.
    pub fn transform_csv(&self, input: &Path, output: &Path, batch_size: usize) -> Result<u64> {
        let schema = &self.profile.schema;
        let width = self.profile.inputs();
        storage::atomic(output, false, |file| {
            let mut writer = csv::Writer::from_writer(file);
            let values = self.profile.numeric_inputs().flat_map(|input| {
                (0..input.values.len()).map(move |j| {
                    if input.edges.is_some() {
                        format!("ramp_{j}_{}", input.name)
                    } else {
                        format!("value_{}", input.name)
                    }
                })
            });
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
