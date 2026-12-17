//! Stable shortlists for CSV streams and reusable CPU sessions.
mod ensemble;
pub use ensemble::EnsembleRankSession;

use super::{Kernel, Predictor, Profile, Row, data, ranking, storage};
use crate::{
    Embeddings, Task,
    matrix::{CsrMatrix, DenseMatrix},
    model::row::RowNetwork,
    ranking::TopK,
};
use anyhow::{Result, ensure};
use std::path::Path;

// A query can straddle any number of batches. Keep the one group reducer
// outside the scan for both native f32 scores and f64 ensemble means.
pub(super) fn report<S: Into<f64>>(
    profile: &Profile,
    path: &Path,
    batch_size: usize,
    cutoffs: &[usize],
    mut score: impl FnMut(&data::Batch) -> Result<Vec<S>>,
) -> Result<ranking::RankingReport> {
    ensure!(
        profile.schema.task == Task::Ranking,
        "top-k evaluation requires a ranking model"
    );
    let mut stats = ranking::RankMetrics::with_cutoffs(cutoffs)?;
    data::batches(path, profile, true, batch_size, |batch| {
        let scores = score(batch)?;
        ensure!(
            scores.len() == batch.y.len(),
            "expected one score per candidate"
        );
        for ((&first, &grade), score) in batch.new_group.iter().zip(&batch.y).zip(scores) {
            stats.add(first, grade, score)?;
        }
        Ok(())
    })?;
    stats.report()
}

pub(super) fn recommend<S: IntoIterator<Item = f64>>(
    profile: &Profile,
    input: &Path,
    output: &Path,
    batch_size: usize,
    (group, item): (&str, &str),
    k: usize,
    mut score: impl FnMut(&data::Batch) -> Result<S>,
) -> Result<u64> {
    ensure!(
        profile.schema.task != Task::Multiclass,
        "recommend requires a scalar score or binary classifier"
    );
    let mut top = TopK::<String>::new(k)?;
    storage::atomic(output, false, |file| {
        let mut writer = csv::Writer::from_writer(file);
        writer.write_record(["group", "rank", "item", "score"])?;
        let mut written = 0;
        let mut current = String::new();
        let mut flush = |group: &str, top: &mut TopK<String>| -> Result<()> {
            top.with_sorted(|entries| {
                for (i, entry) in entries.iter().enumerate() {
                    writer.serialize((group, i + 1, &entry.value, entry.score))?;
                    written += 1;
                }
                Ok(())
            })
        };
        let keys = data::Keys {
            group: Some(group),
            item,
        };
        data::read_batches(input, profile, false, batch_size, Some(keys), |batch| {
            for ((group, item), value) in batch.keys.iter().zip(score(batch)?) {
                if *group != current {
                    flush(&current, &mut top)?;
                    current.clone_from(group);
                }
                top.add_with(value, || item.clone())?;
            }
            Ok(())
        })?;
        flush(&current, &mut top)?;
        writer.flush()?;
        Ok(written)
    })
}

/// One candidate in a [`RankSession`] result.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct RankedRow {
    /// Zero-based position in this query's input, not a catalog ID.
    pub index: usize,
    /// Raw ranking score. Higher is better within this query.
    pub score: f64,
}

struct Scratch {
    numeric: Vec<f32>,
    hidden: Vec<f32>,
    delta: Vec<f32>,
}

/// Reusable CPU workspace for one caller. Create with [`Predictor::rank_session`].
///
/// Each call ranks **one** nonempty query. Results are best first; earlier
/// input rows win exact ties. If the list is shorter than `k`, all rows
/// are returned. Filter ineligible candidates before calling. Keep the
/// corresponding IDs in input order so [`RankedRow::index`] can map back.
///
/// The slice is borrowed until the next mutable use. Use `.to_vec()` to keep
/// it. Calls are independent, including after a rejected input. The session
/// stores one row's scratch and at most `k` hits, not a full score vector.
pub struct RankSession<'a> {
    model: &'a Predictor,
    kernel: Kernel<'a>,
    scratch: Scratch,
    top: TopK<()>,
    results: Vec<RankedRow>,
}

impl Predictor {
    /// Prepare to rank successive candidate lists on CPU, retaining the
    /// first `k` results (1–65,536). Requires a ranking model.
    ///
    /// Scoring uses the serial packed Rust kernel, even with a thread pool.
    /// Share a native predictor and keep one session per caller. With
    /// `torch`, load on CPU; overlapping sessions share a packed copy of
    /// larger networks. LibTorch batch operations can round close scores differently.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// use tabrivet::Row;
    /// // A ranker with two numeric features and no categorical features.
    /// let mut ranker = model.rank_session(2)?;
    /// let ids = ["tea", "cup", "pot"];
    /// let rows = [
    ///     Row::new(&[Some(2.), Some(0.7)], &[]),
    ///     Row::new(&[Some(1.), None], &[]),
    ///     Row::new(&[Some(0.), Some(0.3)], &[]),
    /// ];
    /// for hit in ranker.rank(&rows)? {
    ///     println!("{}: {}", ids[hit.index], hit.score);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn rank_session(&self, k: usize) -> Result<RankSession<'_>> {
        ensure!(
            self.profile.schema.task == Task::Ranking,
            "rank_session requires a ranking model"
        );
        let top = TopK::reserved(k)?;
        let kernel = Kernel::new(self)?;
        ensure!(
            kernel.cpu().is_some(),
            "rank_session requires a CPU predictor"
        );
        let width = self.profile.model.width;
        Ok(RankSession {
            model: self,
            kernel,
            scratch: Scratch {
                numeric: vec![0.; self.profile.numeric_width()],
                hidden: vec![0.; width],
                delta: vec![0.; width],
            },
            top,
            results: Vec::with_capacity(k),
        })
    }
}

impl RankSession<'_> {
    /// Score numeric, categorical or mixed candidates in schema order,
    /// including fitted preprocessing. Active categorical columns go
    /// directly into the first layer, without a dense one-hot buffer.
    /// The input and activation limits are those of [`Predictor::predict_mixed_batch`].
    pub fn rank(&mut self, rows: &[Row<'_>]) -> Result<&[RankedRow]> {
        let model = self.model;
        model.profile.validate_batch(rows.len())?;
        self.select(rows.len(), |net, s, i, out| {
            let row = rows[i];
            s.numeric.fill(0.);
            model.encode_numeric(row, &mut s.numeric, i + 1)?;
            if row.categorical.is_empty() {
                return net.forward(&s.numeric, &mut s.hidden, &mut s.delta, out);
            }
            let levels = model
                .profile
                .category_indices(s.numeric.len(), row.categorical.iter().copied());
            net.forward_mixed(&s.numeric, levels, &mut s.hidden, &mut s.delta, out)
        })
    }

    /// Rank a dense batch from [`Predictor::transform_batch`]. As with
    /// [`Predictor::predict_transformed`], width cannot verify the fitted
    /// feature order, scales, knots and category IDs.
    pub fn rank_transformed(&mut self, inputs: &DenseMatrix) -> Result<&[RankedRow]> {
        let n = self.model.check_transformed(inputs)?;
        let width = inputs.width();
        self.select(n, |net, s, i, out| {
            let input = &inputs.as_flat()[i * width..(i + 1) * width];
            net.forward(input, &mut s.hidden, &mut s.delta, out)
        })
    }

    /// Rank fitted CSR rows directly, including all-zero rows. The input
    /// contract and limits are those of [`Predictor::predict_sparse`].
    pub fn rank_sparse(&mut self, inputs: &CsrMatrix) -> Result<&[RankedRow]> {
        let n = self.model.check_sparse(inputs)?;
        self.select(n, |net, s, i, out| {
            net.forward_sparse(inputs.row(i)?, &mut s.hidden, &mut s.delta, out)
        })
    }

    /// Rank this exact model's unmodified last hidden vectors. Keep
    /// [`Predictor::content_sha256`] with cached vectors; do not normalize
    /// them for cosine search first. See [`Predictor::predict_embeddings`].
    pub fn rank_embeddings(&mut self, vectors: &Embeddings) -> Result<&[RankedRow]> {
        self.model.check_embeddings(vectors)?;
        self.select(vectors.shape().0, |net, _, i, out| {
            net.output(vectors.row(i)?, out)
        })
    }

    /// Retained heap capacity in bytes for numeric input, hidden vectors, selection
    /// and results. Excludes weights (including any packed copy), caller
    /// inputs, allocator overhead and stack. This is not peak process RAM.
    pub fn buffer_bytes(&self) -> usize {
        let s = &self.scratch;
        (s.numeric.capacity() + s.hidden.capacity() + s.delta.capacity()) * size_of::<f32>()
            + self.top.buffer_bytes()
            + self.results.capacity() * size_of::<RankedRow>()
    }

    fn select(
        &mut self,
        rows: usize,
        mut score: impl FnMut(&RowNetwork, &mut Scratch, usize, &mut [f32; 1]) -> Result<()>,
    ) -> Result<&[RankedRow]> {
        let mut out = [0.];
        self.select_by(rows, |net, s, i| {
            score(net, s, i, &mut out)?;
            Ok(f64::from(out[0]))
        })
    }

    // A single head emits f32. A mean can carry additional bits that decide
    // the cutoff, so accept it directly rather than going through that head.
    fn select_by(
        &mut self,
        rows: usize,
        mut score: impl FnMut(&RowNetwork, &mut Scratch, usize) -> Result<f64>,
    ) -> Result<&[RankedRow]> {
        let net = self.kernel.cpu().expect("CPU checked at session setup");
        // A previous query may have failed between two candidate scores.
        self.top.clear();
        self.results.clear();
        for i in 0..rows {
            self.top.add(score(net, &mut self.scratch, i)?, ())?;
        }
        self.top.with_sorted(|entries| {
            self.results.extend(entries.iter().map(|e| RankedRow {
                index: e.index as usize,
                score: e.score,
            }));
        });
        Ok(&self.results)
    }
}
