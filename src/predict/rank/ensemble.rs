//! Reuse one row workspace across members before committing a candidate.
use super::{CsrMatrix, DenseMatrix, Kernel, Predictor, RankSession, RankedRow, Row, RowNetwork};
use anyhow::{Context, Result, ensure};

/// Reusable top-k workspace for a resident ranking [`crate::Ensemble`].
///
/// Create one per caller with [`crate::Ensemble::rank_session`]. Each call
/// ranks one complete, nonempty query. Results borrow the session until
/// its next mutable use. Keep item IDs in input order and look them up by
/// [`RankedRow::index`]. Earlier rows win exact ties. Short queries return
/// every candidate. Failed calls do not affect subsequent queries.
pub struct EnsembleRankSession<'a> {
    first: RankSession<'a>,
    rest: Vec<Kernel<'a>>,
    levels: Vec<usize>,
}

// Begin with the first prediction (including its sign on zero), then add
// in member order. Neither scores nor order statistics are stored per member.
fn mean(
    first: &RowNetwork,
    rest: &[Kernel<'_>],
    mut score: impl FnMut(&RowNetwork, &mut [f32; 1]) -> Result<()>,
) -> Result<f64> {
    let mut out = [0.];
    score(first, &mut out).context("scoring member 1")?;
    let mut sum = f64::from(out[0]);
    for (i, kernel) in rest.iter().enumerate() {
        let net = kernel.cpu().expect("CPU checked at session setup");
        score(net, &mut out).with_context(|| format!("scoring member {}", i + 2))?;
        sum += f64::from(out[0]);
    }
    Ok(sum / (rest.len() + 1) as f64)
}

impl<'a> EnsembleRankSession<'a> {
    pub(in crate::predict) fn new(models: &'a [Predictor], k: usize) -> Result<Self> {
        let (model, others) = models.split_first().context("missing ensemble member")?;
        let first = model.rank_session(k)?;
        let mut rest = Vec::with_capacity(others.len());
        for member in others {
            let kernel = Kernel::new(member)?;
            ensure!(kernel.cpu().is_some(), "rank_session requires CPU models");
            rest.push(kernel);
        }
        // At most one active categorical slot per raw field, even for a
        // very wide vocabulary. A single member can use its iterator directly.
        let levels = if rest.is_empty() {
            Vec::new()
        } else {
            Vec::with_capacity(model.profile.vocabularies.len())
        };
        Ok(Self {
            first,
            rest,
            levels,
        })
    }

    /// Rank borrowed raw rows in schema order. Apply fitted preprocessing
    /// once per candidate, including ramps, missing flags and category IDs.
    /// The input limits match [`crate::Ensemble::predict_mixed_batch`].
    pub fn rank(&mut self, rows: &[Row<'_>]) -> Result<&[RankedRow]> {
        if self.rest.is_empty() {
            return self.first.rank(rows);
        }
        let model = self.first.model;
        model.profile.validate_batch(rows.len())?;
        self.first.select_by(rows.len(), |net, s, i| {
            let row = rows[i];
            s.numeric.fill(0.);
            model.encode_numeric(row, &mut s.numeric, i + 1)?;
            if row.categorical.is_empty() {
                return mean(net, &self.rest, |m, out| {
                    m.forward(&s.numeric, &mut s.hidden, &mut s.delta, out)
                });
            }
            self.levels.clear();
            self.levels.extend(
                model
                    .profile
                    .category_indices(s.numeric.len(), row.categorical.iter().copied()),
            );
            mean(net, &self.rest, |m, out| {
                m.forward_mixed(
                    &s.numeric,
                    self.levels.iter().copied(),
                    &mut s.hidden,
                    &mut s.delta,
                    out,
                )
            })
        })
    }

    /// Rank dense rows in the ensemble's fitted layout. A matching width
    /// cannot verify the input order, scales, knots or category identities.
    pub fn rank_transformed(&mut self, inputs: &DenseMatrix) -> Result<&[RankedRow]> {
        let rows = self.first.model.check_transformed(inputs)?;
        let width = inputs.width();
        self.first.select_by(rows, |net, s, i| {
            let x = &inputs.as_flat()[i * width..(i + 1) * width];
            mean(net, &self.rest, |m, out| {
                m.forward(x, &mut s.hidden, &mut s.delta, out)
            })
        })
    }

    /// Rank fitted CSR rows directly. Omitted cells mean zero after
    /// preprocessing. The sparse and activation limits apply separately.
    pub fn rank_sparse(&mut self, inputs: &CsrMatrix) -> Result<&[RankedRow]> {
        let rows = self.first.model.check_sparse(inputs)?;
        self.first.select_by(rows, |net, s, i| {
            let x = inputs.row(i)?;
            mean(net, &self.rest, |m, out| {
                m.forward_sparse(x, &mut s.hidden, &mut s.delta, out)
            })
        })
    }

    /// Retained heap capacity for one row, kernel handles, the selection
    /// heap and results. Excludes weights (including packed copies), input
    /// data, stack and allocator overhead. This is not process peak RAM.
    pub fn buffer_bytes(&self) -> usize {
        self.first.buffer_bytes()
            + self.rest.capacity() * size_of::<Kernel<'_>>()
            + self.levels.capacity() * size_of::<usize>()
    }
}
