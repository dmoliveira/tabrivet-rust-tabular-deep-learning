//! Explain a single cosine using the search precision and the original lengths.
use super::{Cell, Scan, SparseCosineSession, dot, dot_codes, expand, expand_codes, similarity};
use anyhow::{Context, Result};

/// A shared coordinate in [`SparseCosineSession::explain`]. Float32
/// weights are widened to f64. For Int8, the weights are the independently
/// rounded **codes**, not the original inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CosineTerm {
    /// Zero-based feature ID, e.g. a column of [`crate::features::Tfidf::terms`].
    pub column: u32,
    /// Query weight or code.
    pub query: f64,
    /// Catalog weight or code.
    pub item: f64,
    /// `query * item / (query_length * item_length)`, with both lengths
    /// held fixed. Negative values pull the score down.
    pub contribution: f64,
}

impl SparseCosineSession<'_> {
    /// Return the same cosine as search for one catalog row, streaming
    /// each nonzero contribution in column order. All coordinates count
    /// toward the lengths, even those present on only one side. This
    /// explains the current score; deleting a feature changes the lengths.
    ///
    /// The score uses the original dot product followed by one division
    /// and clamping. Summing individually divided terms may round differently.
    /// A disjoint pair emits no terms; cancelling terms are both emitted.
    /// An error from `emit` stops delivery immediately. Requires no
    /// additional storage for the terms. An inverted index looks up the
    /// requested product by binary search in each relevant posting list.
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let items = CsrMatrix::from_sorted_rows(3, [[(0, 3.), (2, -4.)]])?;
    /// let index = SparseCosineIndex::new(items)?;
    /// let mut search = index.session(1, 128)?;
    /// let query = [(0, 3.), (2, 4.)];
    /// let mut terms = vec![];
    /// let score = search.explain(&query, 0, |t| {
    ///     terms.push((t.column, t.contribution));
    ///     Ok(())
    /// })?;
    /// assert_eq!(terms, [(0, 9. / 25.), (2, -16. / 25.)]);
    /// assert_eq!(score.to_bits(), search.search(&query)?[0].1.to_bits());
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn explain(
        &mut self,
        query: &[Cell],
        id: usize,
        mut emit: impl FnMut(CosineTerm) -> Result<()>,
    ) -> Result<f64> {
        let &length = self.norms.get(id).context("catalog row out of bounds")?;
        self.check_query(query)?;
        let mut term = |column, item: f64, query: f64, scale| -> Result<()> {
            if query != 0. {
                emit(CosineTerm {
                    column,
                    item,
                    query,
                    contribution: item * query / (length * scale),
                })?;
            }
            Ok(())
        };
        let (product, scale) = match &mut self.scan {
            Scan::F32(items, q) => {
                let (scale, negatives) = expand(query, q);
                let row = items.row(id)?;
                for &(j, x) in row {
                    term(j, f64::from(x), f64::from(q[j as usize]), scale)?;
                }
                (dot(row, q, negatives), scale)
            }
            Scan::Int8(items, q) => {
                let scale = expand_codes(query, q);
                let row = items.row(id);
                for &(j, x) in row {
                    term(u32::from(j), f64::from(x), f64::from(q[j as usize]), scale)?;
                }
                (dot_codes(row, q), scale)
            }
            Scan::Inverted(work) => work.explain(query, id, term)?,
        };
        Ok(similarity(product, scale, length))
    }
}
