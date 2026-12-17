//! Item-to-item dot products with products as documents and buyers as terms.
//! Keep one weight per purchase pair, shared by both sides of the product.
use super::{
    CsrMatrix,
    sparse_product::{build_rows, output_limit},
    transpose_into,
};
use crate::features::Bm25Params;
use anyhow::{Result, ensure};

#[cfg(test)]
mod tests;

// Unlike lexical postings, multiply by inverse frequency *after* saturation.
// Rescale only where an f32 count or a length ratio could overflow a product.
fn saturate(count: f64, k1: f64, norm: f64) -> f64 {
    if k1 > f64::MAX / f32::MAX as f64 / 2. {
        count * (1. + k1.recip()) / (count / k1 + norm)
    } else {
        count * (k1 + 1.) / (count + k1 * norm)
    }
}

impl CsrMatrix {
    /// Build an item graph from nonnegative shopper × item counts. Unlike
    /// [`Self::presence_neighbors`], repeated purchases affect each link.
    /// Supply the original counts again as the query to score recommendations.
    ///
    /// For `M` items, let `d` be the shopper's distinct item count and `L`
    /// the sum of an item's counts. Include empty items in the mean length.
    /// Each positive count `x` gets weight
    /// `x × (k1 + 1) / (x + k1 × (1 − b + b × L / mean)) × (ln M − ln(1 + d))`.
    /// Sum products of weights over shared shoppers in row order in f64.
    /// A shopper with `M−1` items contributes zero; one with all `M` has
    /// negative weights whose products are positive.
    ///
    /// This uses the [implicit BM25 recommender's weighting](https://github.com/benfred/implicit/blob/v0.7.3/implicit/nearest_neighbours.py).
    /// Here self-links are removed **before** selecting up to `k` positive
    /// f32 scores per item. Ties favor lower IDs. `k` is 1–65,536. Output
    /// rows are in column order. Use [`Self::ranked_columns`] for rank order.
    ///
    /// `max_bytes` covers the graph's CSR entries and offsets. Scratch uses
    /// one f64 weight and u32 buyer ID per input entry, a u32 cursor per buyer,
    /// offsets and sums per item and one row of touched items. No dense
    /// item × item table. All-zero input gives an empty graph.
    ///
    /// ```
    /// use tabrivet::{features::Bm25Params, matrix::CsrMatrix};
    /// let purchases = CsrMatrix::from_sorted_rows(5, [
    ///     [(0, 3.), (1, 1.)],
    ///     [(0, 1.), (2, 1.)],
    /// ])?;
    /// let graph = purchases.bm25_neighbors(2, Bm25Params::default(), 1024)?;
    /// let seen = CsrMatrix::from_sorted_rows(5, [[(0, 1.)]])?;
    /// let hits = seen.mul_sparse_top_k_excluding(&graph, &seen, 1, 1024)?;
    /// assert_eq!(hits.row(0)?[0].0, 1);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn bm25_neighbors(&self, k: usize, params: Bm25Params, max_bytes: usize) -> Result<Self> {
        params.validate()?;
        let shape = (self.width, self.width);
        output_limit(shape, Some(k), max_bytes)?;
        if self.entries.is_empty() {
            return build_rows(shape, Some(k), max_bytes, |_, _| Ok(()));
        }

        let mut sums = vec![0.; self.width];
        let weights = self.buyer_weights(params, &mut sums)?;
        sums.fill(0.);
        let mut buyers = vec![0u32; self.entries.len()];
        let offsets = transpose_into(self.width, &self.offsets, &self.entries, |i, user, _| {
            buyers[i] = user;
        })?;
        // Visit source items in ascending order. Each visit to a buyer
        // consumes exactly the next weight in that buyer's sorted CSR row.
        // Each row contains at most i32::MAX distinct columns.
        let mut next = vec![0u32; self.shape().0];
        build_rows(shape, Some(k), max_bytes, |i, row| {
            for &user in &buyers[offsets[i]..offsets[i + 1]] {
                let u = user as usize;
                let range = self.offsets[u]..self.offsets[u + 1];
                let left = weights[range.start + next[u] as usize];
                next[u] += 1;
                if left == 0. {
                    continue;
                }
                for (&(item, _), &right) in self.entries[range.clone()].iter().zip(&weights[range])
                {
                    // All weights within this row have the same sign.
                    let sum = &mut sums[item as usize];
                    let product = left * right;
                    if *sum == 0. && product > 0. {
                        row.push((item, 0.));
                    }
                    *sum += product;
                }
            }
            for (item, score) in row {
                let total = std::mem::take(&mut sums[*item as usize]);
                if *item as usize != i {
                    *score = total as f32;
                    ensure!(score.is_finite(), "BM25 link overflow at ({i}, {item})");
                }
            }
            Ok(())
        })
    }

    fn buyer_weights(&self, params: Bm25Params, lengths: &mut [f64]) -> Result<Vec<f64>> {
        let normalize = params.b != 0. && params.k1 != 0.;
        for &(item, count) in &self.entries {
            ensure!(count > 0., "BM25 needs nonnegative counts");
            if normalize {
                lengths[item as usize] += f64::from(count);
            }
        }
        if normalize {
            params.normalize_lengths(lengths);
        } else {
            lengths.fill(1.);
        }
        let log_width = (self.width as f64).ln();
        let mut weights = Vec::new();
        weights.try_reserve_exact(self.entries.len())?;
        for span in self.offsets.windows(2) {
            let items = &self.entries[span[0]..span[1]];
            if items.len() < 2 || items.len() + 1 == self.width {
                weights.resize(span[1], 0.);
                continue;
            }
            let idf = log_width - ((items.len() + 1) as f64).ln();
            if params.k1 == 0. {
                weights.resize(span[1], idf);
                continue;
            }
            weights.extend(items.iter().map(|&(id, count)| {
                saturate(f64::from(count), params.k1, lengths[id as usize]) * idf
            }));
        }
        Ok(weights)
    }
}
