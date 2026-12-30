//! Fit bounded document frequencies on existing sparse count matrices.
use super::tfidf_idf;
use crate::matrix::{CsrBuilder, CsrMatrix};
use anyhow::{Context, Result, ensure};
use std::{cmp::Reverse, collections::BinaryHeap, mem::size_of};

/// How a fitted count-column filter transforms retained values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CsrCountWeight {
    /// Keep the original positive counts.
    Counts,
    /// Take the square root of count times smoothed IDF and L2-normalize each row.
    SqrtIdf,
}

type Candidate = Reverse<(usize, Reverse<u32>)>;

#[derive(Clone, Debug)]
struct Column {
    original: u32,
    frequency: usize,
    idf: f64,
}

/// An immutable, training-fitted column selection for sparse count matrices.
///
/// Frequencies count documents containing a strictly positive coordinate,
/// including empty rows in the document total. Keep the highest frequencies,
/// breaking ties by the lower original column ID; compact IDs follow original
/// column order. A fit with no retained columns is an error.
///
/// Fit and transform reject negative counts, including in discarded columns.
/// [`Self::transform`] never updates the fitted frequencies from query rows.
///
/// ```
/// use tabrivet::features::{CsrCountWeight, CsrFrequencyFilter};
/// use tabrivet::matrix::CsrMatrix;
/// let train = CsrMatrix::from_sorted_rows(4, [
///     vec![(0, 2.), (2, 1.)],
///     vec![(0, 1.), (3, 1.)],
/// ])?;
/// let budget = CsrFrequencyFilter::fit_bytes(train.csr_parts().1.len(), 1)?;
/// let fit = CsrFrequencyFilter::fit(&train, 1, 1, budget)?;
/// assert_eq!(fit.columns().collect::<Vec<_>>(), [(0, 2)]);
/// let query = CsrMatrix::from_sorted_rows(4, [vec![(0, 4.), (3, 8.)]])?;
/// assert_eq!(fit.transform(&query, CsrCountWeight::Counts, 64)?.row(0)?, [(0, 4.)]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct CsrFrequencyFilter {
    input_columns: usize,
    documents: usize,
    columns: Vec<Column>,
}

impl CsrFrequencyFilter {
    /// Worst-case logical bytes needed to fit these stored coordinates.
    ///
    /// This covers the sorting buffer, bounded selection heap and fitted
    /// columns at their respective peak. It does not depend on the input
    /// width. Input storage, vector spare capacity, allocator overhead and
    /// inline/stack state are excluded. A smaller number of distinct columns
    /// does not reduce this conservative preflight reservation.
    pub fn fit_bytes(nonzeros: usize, max_columns: usize) -> Result<usize> {
        ensure!(max_columns > 0, "maximum retained columns must be positive");
        let retained = nonzeros.min(max_columns);
        let scratch = nonzeros
            .checked_mul(size_of::<u32>())
            .context("frequency sorting buffer size overflow")?;
        let candidates = retained
            .checked_mul(size_of::<Candidate>())
            .context("frequency selection buffer size overflow")?;
        let model = retained
            .checked_mul(size_of::<Column>())
            .context("frequency model size overflow")?;
        Ok(scratch
            .checked_add(candidates)
            .context("frequency fitting size overflow")?
            .max(
                candidates
                    .checked_add(model)
                    .context("frequency fitting size overflow")?,
            ))
    }

    /// Fit only on `training`, keeping at most `max_columns` with `min_df`
    /// documents each. Check the logical working budget before reserving.
    ///
    /// Count matrices must contain only positive values. `min_df` and
    /// `max_columns` must be nonzero; `min_df` cannot exceed the row count.
    pub fn fit(
        training: &CsrMatrix,
        min_df: usize,
        max_columns: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let (documents, input_columns) = training.shape();
        ensure!(min_df > 0, "minimum document frequency must be positive");
        ensure!(
            min_df <= documents,
            "minimum frequency exceeds training rows"
        );
        let (_, entries) = training.csr_parts();
        let required = Self::fit_bytes(entries.len(), max_columns)?;
        ensure!(required <= max_bytes, "frequency fit exceeds byte budget");
        ensure!(
            entries
                .iter()
                .all(|&(_, value)| value.is_finite() && value > 0.),
            "count matrices require positive finite values"
        );

        let mut ids = Vec::new();
        ids.try_reserve_exact(entries.len())?;
        ids.extend(entries.iter().map(|&(column, _)| column));
        ids.sort_unstable();

        // Reverse the ranking so the least desirable retained column is
        // at the heap's top: smaller frequency, then larger original ID.
        let mut best = BinaryHeap::<Candidate>::new();
        best.try_reserve_exact(entries.len().min(max_columns))?;
        let mut begin = 0;
        while begin < ids.len() {
            let column = ids[begin];
            let mut end = begin + 1;
            while end < ids.len() && ids[end] == column {
                end += 1;
            }
            let frequency = end - begin;
            if frequency >= min_df {
                let candidate = Reverse((frequency, Reverse(column)));
                if best.len() < max_columns {
                    best.push(candidate);
                } else if best.peek().is_some_and(|worst| candidate < *worst) {
                    *best.peek_mut().expect("a nonempty heap") = candidate;
                }
            }
            begin = end;
        }
        drop(ids);
        ensure!(!best.is_empty(), "no columns meet the minimum frequency");
        let mut columns = Vec::new();
        columns.try_reserve_exact(best.len())?;
        for Reverse((frequency, Reverse(original))) in best {
            columns.push(Column {
                original,
                frequency,
                idf: tfidf_idf(documents, frequency),
            });
        }
        columns.sort_unstable_by_key(|column| column.original);
        Ok(Self {
            input_columns,
            documents,
            columns,
        })
    }

    /// Width expected from every input matrix.
    pub fn input_columns(&self) -> usize {
        self.input_columns
    }

    /// Number of training rows, including empty rows.
    pub fn documents(&self) -> usize {
        self.documents
    }

    /// Original column IDs and training frequencies, in compact output order.
    pub fn columns(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        self.columns
            .iter()
            .map(|column| (column.original as usize, column.frequency))
    }

    /// Project independent rows into the fitted columns.
    ///
    /// `max_bytes` bounds logical output CSR offsets and stored pairs using
    /// the same accounting as [`CsrBuilder`]. The input, fitted model,
    /// spare capacity and allocator overhead are excluded. Empty projected
    /// rows retain their offsets. Extremely small normalized values can
    /// round to zero and are omitted.
    pub fn transform(
        &self,
        matrix: &CsrMatrix,
        weighting: CsrCountWeight,
        max_bytes: usize,
    ) -> Result<CsrMatrix> {
        ensure!(
            matrix.shape().1 == self.input_columns,
            "count matrix width differs from fitted width"
        );
        let (offsets, entries) = matrix.csr_parts();
        ensure!(
            entries
                .iter()
                .all(|&(_, value)| value.is_finite() && value > 0.),
            "count matrices require positive finite values"
        );
        let find = |original| {
            self.columns
                .binary_search_by_key(&original, |column| column.original)
                .ok()
        };
        let mut output = CsrBuilder::new(self.columns.len(), max_bytes)?;
        for pair in offsets.windows(2) {
            let row = &entries[pair[0]..pair[1]];
            let norm = if weighting == CsrCountWeight::SqrtIdf {
                row.iter()
                    .filter_map(|&(original, value)| {
                        find(original).map(|column| f64::from(value) * self.columns[column].idf)
                    })
                    .sum::<f64>()
                    .sqrt()
            } else {
                1.
            };
            output.push_row(row.iter().filter_map(|&(original, value)| {
                let compact = find(original)?;
                let value = match weighting {
                    CsrCountWeight::Counts => value,
                    CsrCountWeight::SqrtIdf => {
                        ((f64::from(value) * self.columns[compact].idf).sqrt() / norm) as f32
                    }
                };
                Some((compact, value))
            }))?;
        }
        output.finish()
    }
}
