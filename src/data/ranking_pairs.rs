//! Size the loss calculation in the training scan, before shuffling.
use super::{Batch, Config, Inspection, Rows, order::permute};
use crate::ranking::{PAIRS_PER_QUERY, pair_seed, pairs};
use anyhow::{Context, Result, ensure};
use serde::Serialize;

/// Exact work for one full pass over the ranking **training** split.
/// Each pair compares one higher grade with one strictly lower grade.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RankingPairs {
    /// Number of updates per full epoch (one per complete query).
    pub queries: u64,
    /// Largest training list, in candidates.
    pub longest_query: usize,
    /// Pairs available before applying the per-query limit.
    pub unequal_pairs: u128,
    /// Pairs selected per epoch, including those that might get zero weight.
    pub pairs_per_epoch: u128,
    /// Queries that draw a sample instead of using all their pairs.
    pub sampled_queries: u64,
}

/// A complete training query after block shuffling. All row numbers are
/// zero-based CSV record positions, excluding the header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct QueryPreview {
    /// One-based epoch number.
    pub epoch: u32,
    /// One-based update within this epoch.
    pub query: u64,
    /// Group key from the training CSV.
    pub group: String,
    /// First record in the source block, before shuffling groups.
    pub block_start: u64,
    /// Number of records in that block (all its queries combined).
    pub block_rows: usize,
    /// First record of this query; its rows stay in CSV order.
    pub first_row: u64,
    /// Relevance of row `first_row + i` at position `i`.
    pub grades: Vec<u8>,
    /// Number of eligible comparisons, before sampling.
    pub unequal_pairs: usize,
    /// Seed for this update, used only if sampling is necessary.
    pub pair_seed: u64,
    /// `[higher_grade_row, lower_grade_row]` in gradient accumulation order.
    /// Selection precedes weighting. See [`crate::ranking::ranknet_pairs`].
    pub pairs: Vec<[u64; 2]>,
    /// Per pair, how many input columns differ after fitted preprocessing.
    /// Zero means the two rows look identical to a deterministic scorer.
    /// Each number and its missing flag count together, as does a one-hot block.
    pub input_differences: Vec<u16>,
}

impl Inspection {
    /// Preview one RankNet update without fitting. Both numbers start at 1.
    /// Reads the training file again to verify its fingerprint and recover
    /// the variable-length groups. Keeps only one permutation and one query.
    /// The schedule assumes training reaches the requested epoch.
    ///
    /// ```
    /// let c = tabrivet::Config::load("examples/cars/ranking.yaml".as_ref())?;
    /// let scan = tabrivet::data::inspect(&c)?;
    /// let update = scan.preview_query(&c, 1, 1)?;
    /// assert_eq!(update.grades.len(), 36);
    /// assert_eq!(update.pairs.len(), update.unequal_pairs);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn preview_query(&self, config: &Config, epoch: u32, query: u64) -> Result<QueryPreview> {
        let work = self
            .ranking_pairs
            .context("query preview requires ranking")?;
        ensure!(
            config.schema.group.is_some() && config.schema == self.profile.schema,
            "query preview schema changed"
        );
        let settings = &config.training;
        self.profile.training_buffers(settings)?;
        ensure!(
            settings.batch_size >= work.longest_query,
            "training group exceeds batch_size"
        );
        ensure!(
            (1..=settings.epochs).contains(&epoch),
            "epoch must be in 1..={}",
            settings.epochs
        );
        ensure!(
            (1..=work.queries).contains(&query),
            "query must be in 1..={}",
            work.queries
        );
        let completed = u64::from(epoch - 1)
            .checked_mul(work.queries)
            .and_then(|n| n.checked_add(query - 1))
            .context("update number overflow")?;
        let pair_seed = pair_seed(settings.seed, completed);
        let width = settings.shuffle_batches as u64;
        let offset = (query - 1) % width;
        let start = query - 1 - offset;
        let end = start.saturating_add(width).min(work.queries);
        let mut rows = Rows::scan(&config.data.train, &config.schema)?;
        let mut group = String::new();
        let mut batch = Batch::default();
        let mut slots = Vec::new();
        let mut counts = Counter::default();
        let (mut seen, mut index, mut selected) = (0, 0, 0);
        let (mut block_start, mut block_rows, mut first_row) = (0, 0, 0);
        while let Some(row) = rows.next()? {
            if row.new_group {
                if seen == start {
                    // Shuffle query positions, not rows. We already know the
                    // length of the final block from the inspection.
                    block_start = index;
                    let mut order: Vec<_> = (start..end).collect();
                    permute(&mut order, settings.seed, epoch - 1, block_start);
                    selected = order[offset as usize] + 1;
                }
                seen += 1;
            }
            if seen > start && seen <= end {
                block_rows += 1;
            }
            if seen == selected {
                if row.new_group {
                    first_row = index;
                    group.push_str(row.group);
                }
                counts.push(row.label, settings.batch_size)?;
                // The same fitted value spans and missing flags as training,
                // with a single slot per category rather than dense one-hot rows.
                batch.append(&self.profile, row.values, row.label)?;
                slots.extend(
                    self.profile
                        .category_slots(0, row.categories().map(Some))
                        .map(|id| id.map_or(u16::MAX, |i| i as u16)),
                );
            }
            index += 1;
        }
        ensure!(
            rows.dataset()? == self.inputs.train && seen == work.queries,
            "training data changed since inspection"
        );
        let unequal_pairs = counts.finish()?.unequal_pairs as usize;
        let stride = self.profile.numeric_width();
        let numbers: Vec<_> = self.profile.numeric_inputs().collect();
        let c = self.profile.vocabularies.len();
        let values = |i: usize| &batch.x[i * stride..(i + 1) * stride];
        let levels = |i: usize| &slots[i * c..(i + 1) * c];
        let (pairs, input_differences) = pairs(&batch.y, pair_seed)?
            .map(|(hi, lo)| {
                let (a, b) = (values(hi), values(lo));
                let numeric = numbers
                    .iter()
                    .filter(|col| {
                        a[col.values.clone()] != b[col.values.clone()]
                            || a[col.missing] != b[col.missing]
                    })
                    .count();
                let categorical = levels(hi)
                    .iter()
                    .zip(levels(lo))
                    .filter(|(a, b)| a != b)
                    .count();
                // There are at most 1024 source columns.
                (
                    [first_row + hi as u64, first_row + lo as u64],
                    (numeric + categorical) as u16,
                )
            })
            .unzip();
        Ok(QueryPreview {
            epoch,
            query,
            group,
            block_start,
            block_rows,
            first_row,
            grades: batch.y.into_iter().map(|y| y as u8).collect(),
            unequal_pairs,
            pair_seed,
            pairs,
            input_differences,
        })
    }
}

#[derive(Default)]
pub(super) struct Counter {
    grades: [u32; 32],
    rows: usize,
    totals: RankingPairs,
}

impl Counter {
    pub(super) fn push(&mut self, label: f32, limit: usize) -> Result<()> {
        ensure!(self.rows < limit, "training group exceeds batch_size");
        self.grades[label as usize] += 1;
        self.rows += 1;
        Ok(())
    }

    pub(super) fn close(&mut self) -> Result<()> {
        if self.rows == 0 {
            return Ok(());
        }
        // At most C(65536, 2) in one query. The two totals can span a
        // u64 number of CSV rows, so widen before accumulating across queries.
        let (mut lower, mut pairs) = (0, 0);
        for count in std::mem::take(&mut self.grades) {
            pairs += lower * count as usize;
            lower += count as usize;
        }
        ensure!(
            pairs > 0,
            "each training group needs at least two relevance levels"
        );
        self.totals.queries += 1;
        self.totals.longest_query = self.totals.longest_query.max(self.rows);
        self.totals.unequal_pairs += pairs as u128;
        self.totals.pairs_per_epoch += pairs.min(PAIRS_PER_QUERY) as u128;
        self.totals.sampled_queries += u64::from(pairs > PAIRS_PER_QUERY);
        self.rows = 0;
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<RankingPairs> {
        self.close()?;
        Ok(self.totals)
    }
}
