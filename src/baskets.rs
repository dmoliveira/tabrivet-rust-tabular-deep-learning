//! Rank purchases from earlier shopping behavior and a fixed product catalog.
//! All items, including repeats, compete by default. For two-stage search,
//! [`Snapshot::rerank`] scores retrieved products in memory,
//! [`Snapshot::rerank_pools`] shares scoring across overlapping pools, and
//! [`Snapshot::shortlist_csv`] exports the same features for offline use.
//! Add [`Snapshot::shopper_votes`] to inspect purchases by similar shoppers.
//! Build a [`PurchaseHistory`] from events without product vectors.
//! [`PurchaseHistory::counts_before`] returns all earlier buyers and
//! [`PurchaseHistory::window`] adds separate evaluation labels.
//! Use [`PurchaseHistory::from_csv`] for an event file or
//! [`PurchaseHistoryBuilder`] to append individual events as they arrive.
//! [`PurchaseLog::history_for`] reads the same
//! purchase counts directly from the log. To borrow one row at a time,
//! create a [`HistorySession`] per caller.
//! Use [`PurchaseLog::before_with_decay`] to favor recent purchases without
//! losing the original purchase history.
//!
//! ```
//! use tabrivet::{baskets::PurchaseLog, features::Tfidf};
//! let catalog = ["green mug", "green teapot", "blue bag"];
//! let text = Tfidf::fit(catalog, 100)?.transform(catalog)?;
//! let log = PurchaseLog::from_sparse(text, [(2, 75, 0), (5, 75, 1)])?;
//! let before = log.before(5)?; // day 5 is not yet visible
//! assert_eq!(before.shoppers(), [75]);
//! assert_eq!(before.history().row(0)?, [(0, 1.)]);
//! # Ok::<(), anyhow::Error>(())
//! ```
use crate::{
    Metrics, RankingReport,
    matrix::{CsrBuilder, CsrMatrix, DenseMatrix, normalize},
    ranking::{Diversifier, RankMetrics},
    storage,
};
use anyhow::{Context, Result, ensure};
use std::{ops::Range, path::Path, sync::OnceLock};

mod affinity;
mod peers;
mod purchases;
mod rerank;
mod selected;
mod window;
pub use peers::{ShopperMatch, ShopperVotes};
use purchases::{Items, Visits};
pub use purchases::{PurchaseHistory, PurchaseHistoryBuilder};
pub use rerank::ProductScore;
pub use selected::HistorySession;
pub use window::PurchaseWindow;

/// One event is a `(day, shopper ID, zero-based item index)` triple.
/// Product rows must describe the catalog as known at the earliest cutoff.
pub struct PurchaseLog {
    items: Catalog,
    events: PurchaseHistory,
}

enum Catalog {
    Dense(DenseMatrix),
    Sparse(CsrMatrix),
}

impl Catalog {
    fn sparse(items: CsrMatrix) -> Result<Self> {
        ensure!(
            items.shape().1 <= 1 << 20,
            "sparse catalog profile exceeds 4 MiB"
        );
        Ok(Self::Sparse(items))
    }

    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Dense(x) => x.shape(),
            Self::Sparse(x) => x.shape(),
        }
    }

    fn similarity(&self, item: usize, profile: &[f32]) -> Result<f32> {
        let score = match self {
            Self::Dense(x) => profile
                .iter()
                .zip(x.row(item)?)
                .map(|(a, b)| a * b)
                .sum::<f32>(),
            Self::Sparse(x) => x
                .row(item)?
                .iter()
                .fold(0., |sum, &(j, w)| sum + profile[j as usize] * w),
        };
        Ok(score.clamp(-1., 1.))
    }
}

#[derive(Default)]
struct Scratch<'a> {
    profile: Vec<f32>,
    associations: Vec<f32>,
    skip_similarity: bool,
    skip_co_purchase: bool,
    neighbors: &'a [usize],
    votes: peers::Votes,
}

/// A frozen prefix of the event stream. Contains no future outcomes.
pub struct Snapshot<'a> {
    cutoff: u32,
    items: &'a Catalog,
    shoppers: Vec<u64>,
    history: CsrMatrix,
    // One age per history cell, sharing its row offsets.
    ages: Vec<u32>,
    related: OnceLock<Result<DenseMatrix>>,
    postings: OnceLock<Result<peers::Buyers>>,
    buyers: Vec<usize>,
    recent: Vec<usize>,
}

/// Ranking labels with or without the constant-grade groups RankNet cannot train on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// Keep only queries containing both purchased and unpurchased products.
    Train,
    /// Include every shopper in the history, even those with no purchases in the window.
    Evaluate,
}

/// Scores on the exact same rows and in the same tie order as the exported file.
#[derive(Debug, serde::Serialize)]
pub struct Baselines<T = Metrics> {
    /// Number of different shoppers who bought the product before the cutoff.
    pub popularity: T,
    /// Number of earlier days on which this shopper bought the product.
    pub repeats: T,
    /// Cosine of the item vector and the shopper's purchase-weighted profile.
    pub content: T,
}

impl Baselines<RankingReport> {
    /// Keep just the standard NDCG@10 and MRR@10 reports.
    pub fn into_metrics(self) -> Baselines {
        Baselines {
            popularity: self.popularity.metrics,
            repeats: self.repeats.metrics,
            content: self.content.metrics,
        }
    }
}

impl PurchaseHistory {
    /// Attach one dense row per product in product ID order. The log takes
    /// ownership of the existing index and normalizes the vectors in place
    /// as in [`PurchaseLog::new`]. Use only features known at prediction time.
    pub fn with_dense_items(self, items: DenseMatrix) -> Result<PurchaseLog> {
        self.attach(Catalog::Dense(items))
    }

    /// Attach a sparse catalog in product ID order without copying or
    /// reindexing purchases. The matrix must have [`Self::item_count`]
    /// rows and at most 2²⁰ columns. See [`PurchaseLog::from_sparse`].
    ///
    /// ```
    /// use tabrivet::{baskets::PurchaseHistory, features::Tfidf};
    /// let sales = PurchaseHistory::new(2, [(1, 7, 0), (5, 7, 1)])?;
    /// let names = ["green mug", "green teapot"];
    /// let items = Tfidf::fit(names, 100)?.transform(names)?;
    /// let log = sales.with_sparse_items(items)?;
    /// let (past, labels) = log.window(5..6)?;
    /// assert_eq!(past.history().row(0)?, [(0, 1.)]);
    /// assert_eq!(labels.row(0)?, [(1, 1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn with_sparse_items(self, items: CsrMatrix) -> Result<PurchaseLog> {
        self.attach(Catalog::sparse(items)?)
    }

    fn attach(self, mut items: Catalog) -> Result<PurchaseLog> {
        ensure!(
            items.shape().0 == self.item_count(),
            "expected one catalog row for each of {} products",
            self.item_count()
        );
        match &mut items {
            Catalog::Dense(x) => x.normalize_rows(),
            Catalog::Sparse(x) => x.normalize_rows(),
        }
        Ok(PurchaseLog {
            items,
            events: self,
        })
    }
}

impl PurchaseLog {
    /// Group events by shopper and day, collapsing same-day duplicates.
    /// Reuse the log across cutoffs without sorting earlier purchases again.
    /// Item vectors are L2-normalized once. A zero vector gives no content signal.
    /// Use 2–4096 products to bound the item × item matrix to 64 MiB.
    pub fn new(
        items: DenseMatrix,
        events: impl IntoIterator<Item = (u32, u64, usize)>,
    ) -> Result<Self> {
        PurchaseHistory::new(items.shape().0, events)?.with_dense_items(items)
    }

    /// As [`Self::new`], but keep product vectors in CSR, e.g. the output
    /// of [`crate::features::Tfidf::transform`]. Each pass reuses one dense
    /// shopper profile of up to 2²⁰ floats (4 MiB). The optional co-purchase
    /// table is dense and supports 2–4096 products.
    pub fn from_sparse(
        items: CsrMatrix,
        events: impl IntoIterator<Item = (u32, u64, usize)>,
    ) -> Result<Self> {
        let items = Catalog::sparse(items)?;
        PurchaseHistory::new(items.shape().0, events)?.attach(items)
    }

    /// Borrow the event index, for instance to compute
    /// [`PurchaseHistory::purchased_items`] for a candidate list.
    pub fn purchases(&self) -> &PurchaseHistory {
        &self.events
    }

    /// Drop the product vectors and keep the indexed events without
    /// sorting or copying them again. Use [`PurchaseHistory::with_dense_items`]
    /// or [`PurchaseHistory::with_sparse_items`] to attach new vectors.
    pub fn into_purchases(self) -> PurchaseHistory {
        self.events
    }

    /// Build history strictly before `cutoff`. Day numbers need only be
    /// consistent: the recent buyer count looks back 30 days. Accessing
    /// the history alone never builds the square co-purchase table.
    /// Returns an error if the log has no purchases before `cutoff`.
    /// For counts in a specific shopper order, see [`Self::history_for`].
    /// For all counts without a snapshot, use `log.purchases().counts_before(cutoff, max_bytes)`.
    pub fn before(&self, cutoff: u32) -> Result<Snapshot<'_>> {
        self.snapshot(cutoff, |_, _| Ok(()))
    }

    fn snapshot(
        &self,
        cutoff: u32,
        mut observe: impl FnMut(&Items, Visits<'_>) -> Result<()>,
    ) -> Result<Snapshot<'_>> {
        let mut shoppers = Vec::new();
        let mut ages = Vec::new();
        let n = self.items.shape().0;
        let mut recent = vec![0; n];
        let mut buyers = vec![0; n];
        let mut stats = vec![(0u32, 0u32); n];
        let mut history = CsrBuilder::new(n, usize::MAX)?;
        for (shopper, past, _) in self.events.split(cutoff) {
            let mut seen = Items::new();
            for (day, item) in past.clone() {
                let item = item as usize;
                seen.insert(item);
                let (count, last) = &mut stats[item];
                // At most `cutoff` distinct days can precede it.
                *count += 1;
                *last = day;
            }
            observe(&seen, past)?;
            shoppers.push(shopper);
            history.push_row(seen.iter().map(|item| {
                let (count, day) = std::mem::take(&mut stats[item]);
                buyers[item] += 1;
                recent[item] += usize::from(cutoff - day <= 30);
                ages.push(cutoff - day);
                (item, count as f32)
            }))?;
        }
        ensure!(!shoppers.is_empty(), "no purchases before day {cutoff}");
        Ok(Snapshot {
            cutoff,
            items: &self.items,
            shoppers,
            history: history.finish()?,
            ages,
            related: OnceLock::new(),
            postings: OnceLock::new(),
            buyers,
            recent,
        })
    }

    /// Freeze features before `window.start` and return **separate** binary
    /// labels for `[start, end)` in the same shopper × item order. Buyers
    /// with no earlier history are excluded. A product bought on several days
    /// counts once. Use all labels for [`crate::ranking::report_shortlists`],
    /// even when some products never reach the ranker.
    /// For counts and labels alone, see [`PurchaseHistory::window`].
    pub fn window(&self, window: Range<u32>) -> Result<(Snapshot<'_>, CsrMatrix)> {
        ensure!(!window.is_empty(), "expected a nonempty purchase window");
        let snapshot = self.before(window.start)?;
        let labels = self.labels_until(&snapshot, window.end)?;
        Ok((snapshot, labels))
    }

    /// Label a frozen snapshot from **this log**, including the cutoff day
    /// and excluding `end`. Return binary purchases in its shopper × item
    /// order. Shoppers with no purchases in the interval keep empty rows.
    /// Use after [`Self::before_with_decay`] to evaluate without rebuilding
    /// the prefix. [`Self::window`] combines the two steps for plain counts.
    pub fn labels_until(&self, snapshot: &Snapshot<'_>, end: u32) -> Result<CsrMatrix> {
        ensure!(
            std::ptr::eq(snapshot.items, &self.items),
            "snapshot belongs to a different purchase log"
        );
        ensure!(snapshot.cutoff < end, "expected a nonempty purchase window");
        let mut labels = CsrBuilder::new(self.items.shape().0, usize::MAX)?;
        for (_, _, future) in self.events.split(snapshot.cutoff) {
            window::push_labels(&mut labels, future, end)?;
        }
        labels.finish()
    }

    /// Stream labeled candidates to a **new** CSV. Supply non-overlapping
    /// ranges in time order. For each `[start, end)`, freeze features before
    /// `start` and label purchases only inside the range. Earlier windows
    /// become observable history; previously unseen shoppers enter next time.
    pub fn write_csv(
        &self,
        path: &Path,
        windows: &[Range<u32>],
        split: Split,
    ) -> Result<Baselines> {
        Ok(self
            .write_csv_with_report(path, windows, split, &[10])?
            .into_metrics())
    }

    /// As [`Self::write_csv`], with matched shortlist diagnostics for each
    /// baseline in the same pass. Use the same `cutoffs` with
    /// [`crate::Predictor::ranking_report`] to compare a fitted model.
    pub fn write_csv_with_report(
        &self,
        path: &Path,
        windows: &[Range<u32>],
        split: Split,
        cutoffs: &[usize],
    ) -> Result<Baselines<RankingReport>> {
        self.write_csv_with_votes(path, windows, split, cutoffs, &[])
    }

    /// Like [`Self::write_csv_with_report`], appending optional `vote{k}`
    /// columns after `bought`. `cutoffs` sets the baseline list lengths;
    /// `neighbors` sets the shopper counts (up to eight increasing values
    /// in 1..=4096). For example, `&[10, 200]` adds `vote10` and `vote200`.
    ///
    /// All shoppers with earlier purchases can vote, even if they have
    /// no labels in this window. See [`Snapshot::shopper_votes`] for weights.
    pub fn write_csv_with_votes(
        &self,
        path: &Path,
        windows: &[Range<u32>],
        split: Split,
        cutoffs: &[usize],
        neighbors: &[usize],
    ) -> Result<Baselines<RankingReport>> {
        peers::validate(neighbors)?;
        ensure!(
            !windows.is_empty()
                && windows.iter().all(|w| !w.is_empty())
                && windows.windows(2).all(|w| w[0].end <= w[1].start),
            "expected increasing, non-overlapping purchase windows"
        );
        storage::atomic(path, false, |file| {
            let mut writer = csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(file);
            writer.write_record(columns(true, neighbors))?;
            let mut popularity = RankMetrics::with_cutoffs(cutoffs)?;
            let mut repeats = RankMetrics::with_cutoffs(cutoffs)?;
            let mut content = RankMetrics::with_cutoffs(cutoffs)?;
            let mut scratch = Scratch {
                neighbors,
                ..Scratch::default()
            };
            for window in windows {
                let (snapshot, labels) = self.window(window.clone())?;
                for row in 0..snapshot.shoppers.len() {
                    let bought = labels.row(row)?;
                    if split == Split::Train
                        && (bought.is_empty() || bought.len() == self.items.shape().0)
                    {
                        continue;
                    }
                    let mut hits = bought.iter().peekable();
                    let key = snapshot.key(row);
                    snapshot.visit(row, None, &mut scratch, |candidate, votes| {
                        let label =
                            u8::from(hits.next_if(|e| e.0 as usize == candidate.item).is_some());
                        writer.serialize((&key, &candidate, label, votes))?;
                        let first = candidate.item == 0;
                        popularity.add(first, label.into(), candidate.buyers as f32)?;
                        repeats.add(first, label.into(), candidate.days)?;
                        content.add(first, label.into(), candidate.similarity)
                    })?;
                }
            }
            writer.flush()?;
            Ok(Baselines {
                popularity: popularity.report()?,
                repeats: repeats.report()?,
                content: content.report()?,
            })
        })
    }
}

const COLUMNS: [&str; 9] = [
    "query",
    "item",
    "buyers",
    "recent_buyers",
    "days",
    "distinct_items",
    "similarity",
    "co_purchase",
    "days_since",
];

fn columns(labeled: bool, neighbors: &[usize]) -> Vec<String> {
    COLUMNS
        .into_iter()
        .chain(labeled.then_some("bought"))
        .map(str::to_owned)
        .chain(neighbors.iter().map(|k| format!("vote{k}")))
        .collect()
}

#[derive(serde::Serialize)]
struct Candidate {
    item: usize,
    buyers: usize,
    recent_buyers: usize,
    days: f32,
    distinct_items: usize,
    similarity: f32,
    co_purchase: f32,
    days_since: Option<u32>,
}

impl Snapshot<'_> {
    /// One shopper ID per row of [`Self::history`], in ascending order.
    pub fn shoppers(&self) -> &[u64] {
        &self.shoppers
    }

    /// Shopper × item purchase-day counts in compressed sparse rows.
    /// Counts are stored as `f32` and may round above 2²⁴ distinct days.
    pub fn history(&self) -> &CsrMatrix {
        &self.history
    }

    /// Take the shopper IDs and purchase-day counts without copying either
    /// buffer. Row `i` belongs to `shoppers[i]`. Use this after any label,
    /// age or graph operations: consuming the snapshot releases those
    /// extra buffers and the result no longer borrows the purchase log.
    ///
    /// ```
    /// use tabrivet::{baskets::PurchaseLog, matrix::DenseMatrix};
    /// let (shoppers, history) = {
    ///     let items = DenseMatrix::from_flat(1, vec![1.; 3])?;
    ///     let events = [(1, 9, 2), (1, 5, 1), (2, 9, 2), (3, 7, 0)];
    ///     let log = PurchaseLog::new(items, events)?;
    ///     log.before(3)?.into_history()
    /// };
    /// assert_eq!(shoppers, [5, 9]);
    /// assert_eq!(history.row(1)?, [(2, 2.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn into_history(self) -> (Vec<u64>, CsrMatrix) {
        (self.shoppers, self.history)
    }

    /// Days since the last purchase of each item in `history().row(row)`,
    /// in the same order. Only previously purchased items appear. The slice
    /// borrows the snapshot; reading a row doesn't allocate.
    ///
    /// ```
    /// use tabrivet::{baskets::PurchaseLog, matrix::DenseMatrix};
    /// let items = DenseMatrix::from_flat(1, vec![1.; 3])?;
    /// let log = PurchaseLog::new(items, [(2, 7, 2), (3, 7, 0), (5, 7, 2), (6, 7, 1)])?;
    /// let past = log.before(6)?;
    /// assert_eq!(past.shoppers(), [7]);
    /// assert_eq!(past.history().row(0)?, [(0, 1.), (2, 2.)]);
    /// assert_eq!(past.item_ages(0)?, [3, 1]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn item_ages(&self, row: usize) -> Result<&[u32]> {
        let cells = self
            .history
            .row_range(row)
            .context("shopper row out of bounds")?;
        Ok(&self.ages[cells])
    }

    /// Days since this shopper's last purchase of any catalog item at
    /// prediction time. Supply the zero-based row in [`Self::shoppers`].
    pub fn days_since_last_purchase(&self, row: usize) -> Result<u32> {
        self.item_ages(row)?
            .iter()
            .min()
            .copied()
            .context("empty history")
    }

    /// Spread similar products apart using the log's frozen item vectors
    /// without copying the catalog. For a behavioral alternative, transpose
    /// [`Self::history`] and pass the item × shopper counts to
    /// [`Diversifier::sparse`].
    pub fn content_diversifier(&self) -> Result<Diversifier<'_>> {
        match self.items {
            Catalog::Dense(x) => Diversifier::dense(x),
            Catalog::Sparse(x) => Diversifier::sparse(x),
        }
    }

    /// Product × product cosines based on shared shoppers, counting each
    /// shopper once per product. This materializes and caches the dense
    /// matrix (up to 64 MiB) on first use. CSV export and models using
    /// `co_purchase` share this cache. As with [`CsrMatrix::presence_cosines`],
    /// at most 2²⁴ shoppers can contribute to the exact counts.
    /// For sparse item retrieval use [`CsrMatrix::presence_neighbors`] on
    /// [`Self::history`] instead.
    pub fn co_purchase_cosines(&self) -> Result<&DenseMatrix> {
        self.related
            .get_or_init(|| self.history.presence_cosines(64 << 20))
            .as_ref()
            .map_err(|e| anyhow::anyhow!("computing co-purchases: {e:#}"))
    }

    /// Write unlabeled rows for `Predictor::recommend_csv`. The same feature
    /// code produces training, evaluation and serving rows.
    pub fn candidates_csv(&self, path: &Path) -> Result<()> {
        self.candidates_csv_with_votes(path, None, &[])
    }

    /// Export only the nonzero locations of a shopper × item matrix, in
    /// ascending item order within each shopper. Use the exact row and column
    /// order of [`Self::history`]. Empty lists emit no records. Scores in the
    /// matrix select membership only; features match [`Self::candidates_csv`].
    /// The same product co-purchase table is shared across all shoppers.
    pub fn shortlist_csv(&self, path: &Path, shortlist: &CsrMatrix) -> Result<()> {
        self.candidates_csv_with_votes(path, Some(shortlist), &[])
    }

    fn check_shape(&self, shortlist: &CsrMatrix) -> Result<()> {
        ensure!(
            shortlist.shape() == self.history.shape(),
            "expected a shortlist with the same shopper × item shape as the history"
        );
        Ok(())
    }

    fn key(&self, row: usize) -> String {
        format!("{:010}-{:020}", self.cutoff, self.shoppers[row])
    }

    /// Export unlabeled candidates with the same optional `vote{k}` columns
    /// as [`PurchaseLog::write_csv_with_votes`]. `None` exports the full
    /// catalog. A shortlist limits output only: neighbors are always chosen
    /// from the complete history before the cutoff.
    pub fn candidates_csv_with_votes(
        &self,
        path: &Path,
        shortlist: Option<&CsrMatrix>,
        neighbors: &[usize],
    ) -> Result<()> {
        peers::validate(neighbors)?;
        if let Some(pool) = shortlist {
            self.check_shape(pool)?;
        }
        storage::atomic(path, false, |file| {
            let mut writer = csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(file);
            writer.write_record(columns(false, neighbors))?;
            let mut scratch = Scratch {
                neighbors,
                ..Scratch::default()
            };
            for row in 0..self.shoppers.len() {
                let selected = shortlist.map(|m| m.row(row)).transpose()?;
                let key = self.key(row);
                self.visit(row, selected, &mut scratch, |candidate, votes| {
                    Ok(writer.serialize((&key, candidate, votes))?)
                })?;
            }
            Ok(writer.flush()?)
        })
    }

    fn visit(
        &self,
        row: usize,
        selected: Option<&[(u32, f32)]>,
        scratch: &mut Scratch<'_>,
        mut emit: impl FnMut(Candidate, &[f32]) -> Result<()>,
    ) -> Result<()> {
        if selected.is_some_and(<[_]>::is_empty) {
            return Ok(());
        }
        let Scratch {
            profile,
            associations,
            skip_similarity,
            skip_co_purchase,
            neighbors,
            votes,
        } = scratch;
        if !neighbors.is_empty() {
            votes.fill(&self.history, self.postings()?, row, neighbors)?;
        }
        let related = if *skip_co_purchase {
            None
        } else {
            Some(self.co_purchase_cosines()?)
        };
        if !*skip_similarity {
            profile.resize(self.items.shape().1, 0.);
            match self.items {
                Catalog::Dense(x) => self.history.mul_dense_row(row, x, profile)?,
                Catalog::Sparse(x) => self.history.mul_sparse_row(row, x, profile)?,
            }
            normalize(profile);
        }
        let purchases = self.history.row(row)?;
        let total = purchases.iter().map(|p| p.1).sum::<f32>();
        let mut iter = purchases.iter().zip(self.item_ages(row)?).peekable();
        let mut candidate = |item: usize, association: f32| {
            while iter.peek().is_some_and(|(p, _)| (p.0 as usize) < item) {
                iter.next();
            }
            let (days, days_since) = iter
                .next_if(|(p, _)| p.0 as usize == item)
                .map_or((0., None), |(p, &age)| (p.1, Some(age)));
            emit(
                Candidate {
                    item,
                    buyers: self.buyers[item],
                    recent_buyers: self.recent[item],
                    days,
                    distinct_items: purchases.len(),
                    similarity: if *skip_similarity {
                        0.
                    } else {
                        self.items.similarity(item, profile)?
                    },
                    // Exclude the product's perfect similarity to itself.
                    co_purchase: ((association - days) / total).clamp(0., 1.),
                    days_since,
                },
                votes.item(item),
            )
        };
        if let Some(list) = selected {
            for &(item, _) in list {
                let item = item as usize;
                // Presence cosines are symmetric: read only the selected
                // product's row and accumulate in the same purchase order.
                let sum = if let Some(table) = related {
                    let weights = table.row(item)?;
                    purchases
                        .iter()
                        .map(|&(i, days)| days * weights[i as usize])
                        .sum()
                } else {
                    0.
                };
                candidate(item, sum)?;
            }
        } else if let Some(table) = related {
            associations.resize(self.items.shape().0, 0.);
            self.history.mul_dense_row(row, table, associations)?;
            for (item, &sum) in associations.iter().enumerate() {
                candidate(item, sum)?;
            }
        } else {
            for item in 0..self.items.shape().0 {
                candidate(item, 0.)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(path: &Path) -> Result<Vec<Vec<String>>> {
        Ok(csv::Reader::from_path(path)?
            .records()
            .map(|row| row.map(|r| r.iter().map(str::to_owned).collect()))
            .collect::<csv::Result<_>>()?)
    }

    #[test]
    fn changing_future_outcomes_cannot_change_candidates_or_profiles() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let items = DenseMatrix::from_flat(2, vec![0., 1., 1., 0., 0., 0.])?;
        let history = [(2, 99, 1), (9, 7, 0), (39, 7, 0), (39, 7, 0), (10, 99, 1)];
        let past = PurchaseLog::new(items.clone(), history)?;
        let log = PurchaseLog::new(
            items,
            history
                .into_iter()
                .chain([(40, 7, 2), (41, 7, 2), (40, 3, 0), (50, 99, 0)]),
        )?;
        let snapshot = log.before(40)?;
        assert_eq!(snapshot.shoppers(), &[7, 99]);
        assert_eq!(snapshot.history().get(0, 0)?, 2.);
        let buffers = |shoppers: &[u64], history: &CsrMatrix| {
            let (offsets, cells) = history.csr_parts();
            (shoppers.as_ptr(), offsets.as_ptr(), cells.as_ptr())
        };
        let original = buffers(snapshot.shoppers(), snapshot.history());
        let (ids, counts) = snapshot.into_history();
        assert_eq!(buffers(&ids, &counts), original);
        let prefix = past.before(40)?;
        assert_eq!(ids, prefix.shoppers());
        assert_eq!(&counts, prefix.history());
        let serving = dir.path().join("unlabeled.csv");
        let test = dir.path().join("eval.csv");
        let train = dir.path().join("train.csv");
        prefix.candidates_csv(&serving)?;
        let window = 40..50;
        let scores = log.write_csv(&test, std::slice::from_ref(&window), Split::Evaluate)?;
        log.write_csv(&train, std::slice::from_ref(&window), Split::Train)?;
        let mut labeled = rows(&test)?;
        assert_eq!(labeled.len(), 6);
        assert_eq!(rows(&train)?, labeled[..3]);
        assert_eq!(labeled[0][1..7], ["0", "1", "1", "2.0", "1", "1.0"]);
        assert_eq!(labeled[0][8], "1");
        assert_eq!(labeled[1][8], "");
        assert_eq!(labeled[4][3], "1"); // day 10 is included at the 30-day boundary
        assert_eq!(
            labeled
                .iter_mut()
                .map(|r| r.pop().unwrap())
                .collect::<Vec<_>>(),
            ["0", "0", "1", "0", "0", "0"]
        );
        assert_eq!(labeled, rows(&serving)?);
        assert!(matches!(
            scores.content,
            Metrics::Ranking {
                groups: 2,
                skipped_zero_gain: 1,
                ..
            }
        ));
        assert_eq!(scores.content.score(), 0.5);
        Ok(())
    }

    #[test]
    fn vote_features_include_unlabeled_neighbors_and_exclude_future_purchases() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let items = DenseMatrix::from_flat(1, vec![1.; 4])?;
        let prior = [(1, 8, 0), (1, 9, 0), (1, 9, 2), (2, 9, 2), (2, 10, 1)];
        let log = PurchaseLog::new(
            items.clone(),
            prior.into_iter().chain([(3, 8, 3), (4, 9, 3)]),
        )?;
        let early = PurchaseLog::new(items, prior)?;
        let snapshot = early.before(3)?;
        let output = dir.path().join("labeled.csv");
        let serving = dir.path().join("candidates.csv");
        let window = 3..4;
        let windows = std::slice::from_ref(&window);
        for bad in [
            &[2, 1][..],
            &[1, 1],
            &[0],
            &[4097],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9],
        ] {
            assert!(
                log.write_csv_with_votes(&output, windows, Split::Train, &[10], bad)
                    .is_err()
            );
            assert!(
                snapshot
                    .candidates_csv_with_votes(&serving, None, bad)
                    .is_err()
            );
        }
        assert!(!output.exists() && !serving.exists());
        log.write_csv_with_votes(&output, windows, Split::Train, &[10], &[1, 10])?;
        snapshot.candidates_csv_with_votes(&serving, None, &[1, 10])?;
        let mut train = rows(&output)?;
        let full = rows(&serving)?;
        assert_eq!(train.len(), 4);
        assert_eq!(full.len(), 12);
        assert_eq!(train[3].remove(9), "1");
        for row in &mut train[..3] {
            assert_eq!(row.remove(9), "0");
        }
        assert_eq!(train, full[..4]);
        // Shopper 9 has no training query, but bought item 2 before the cutoff.
        assert_eq!(train[2][9..], ["1.0", "1.0"]);
        assert_eq!(train[3][9..], ["0.0", "0.0"]);
        let pool = CsrMatrix::from_triplets(3, 4, [(0, 2, 1.), (2, 1, 1.)])?;
        let selected = dir.path().join("selected.csv");
        snapshot.candidates_csv_with_votes(&selected, Some(&pool), &[1, 10])?;
        assert_eq!(rows(&selected)?, [full[2].clone(), full[9].clone()]);
        Ok(())
    }

    #[test]
    fn invalid_catalog_or_window_never_publishes_partial_rows() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("table.csv");
        let items = DenseMatrix::from_flat(1, vec![1., 2.])?;
        assert!(PurchaseLog::new(items.clone(), [(0, 0, 2)]).is_err());
        let wide = CsrMatrix::from_triplets(2, (1 << 20) + 1, [])?;
        assert!(
            PurchaseHistory::new(2, [])?
                .with_sparse_items(wide.clone())
                .is_err()
        );
        assert!(
            PurchaseHistory::new(3, [])?
                .with_dense_items(items.clone())
                .is_err()
        );
        assert!(
            PurchaseHistory::new(3, [])?
                .with_sparse_items(CsrMatrix::from_triplets(2, 1, [])?)
                .is_err()
        );
        assert!(PurchaseLog::from_sparse(wide, []).is_err());
        let log = PurchaseLog::new(items, [(2, 0, 1), (20, 0, 0)])?;
        assert!(log.before(2).is_err());
        assert!(
            log.write_csv(&path, &[3..22, 20..40], Split::Train)
                .is_err()
        );
        assert!(
            log.write_csv(&path, &[3..10, 10..20], Split::Evaluate)
                .is_err()
        );
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn sparse_and_dense_catalogs_emit_identical_training_and_serving_features() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let items = CsrMatrix::from_triplets(
            4,
            10,
            [(0, 0, 3.), (0, 9, -4.), (1, 0, -3.), (1, 9, 4.), (3, 9, 2.)],
        )?;
        // First shopper's profile cancels, and the third product has no text.
        let events = [
            (1, 8, 0),
            (1, 8, 1),
            (2, 16, 0),
            (3, 16, 0),
            (3, 24, 2),
            (5, 8, 3),
            (6, 16, 1),
            (7, 24, 3),
            (9, 8, 1),
        ];
        let dense = PurchaseLog::new(items.to_dense(160)?, events)?;
        let sparse = PurchaseLog::from_sparse(items.clone(), events)?;
        let mut builder = PurchaseHistoryBuilder::new(4, events.len() as u32)?;
        for (day, id, item) in events.into_iter().rev() {
            builder.push(day, id, item)?;
        }
        let streamed = builder.finish()?.with_dense_items(items.to_dense(160)?)?;
        let check = |n: usize, log: &PurchaseLog| -> Result<()> {
            log.write_csv(
                &dir.path().join(format!("{n}.csv")),
                &[5..8, 8..10],
                Split::Train,
            )?;
            let now = log.before(8)?;
            let content = now.content_diversifier()?;
            assert_eq!(content.positive_cosine(0, 1)?, Some(0.));
            assert_eq!(content.positive_cosine(0, 2)?, None);
            assert_eq!(content.rerank(&[1, 3, 0], 2, 4)?, [1, 0]);
            now.shortlist_csv(&dir.path().join(format!("pool-{n}.csv")), now.history())
        };
        check(0, &dense)?;
        check(1, &sparse)?;
        check(2, &streamed)?;
        let replaced = streamed.into_purchases().with_sparse_items(items)?;
        check(3, &replaced)?;
        for prefix in ["", "pool-"] {
            let read = |i| std::fs::read(dir.path().join(format!("{prefix}{i}.csv")));
            let expected = read(0)?;
            for n in 1..4 {
                assert_eq!(read(n)?, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn shortlists_preserve_catalog_features_and_full_window_labels() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let items = DenseMatrix::from_flat(2, vec![2., 1., 0., 1., 1., 1., 3., 4.])?;
        let log = PurchaseLog::new(
            items,
            [
                (1, 80, 3),
                (2, 80, 0),
                (3, 80, 3),
                (1, 20, 2),
                (2, 50, 0),
                (3, 50, 3),
                (4, 50, 1),
                (5, 80, 3),
                (6, 80, 3),
                (6, 80, 1),
                (5, 20, 2),
                (5, 99, 2),
                (7, 50, 2),
            ],
        )?;
        let (snapshot, labels) = log.window(5..7)?;
        assert_eq!(snapshot.shoppers(), [20, 50, 80]);
        assert_eq!(labels.shape(), snapshot.history().shape());
        assert_eq!(labels.row(0)?, [(2, 1.)]);
        assert!(labels.row(1)?.is_empty());
        assert_eq!(labels.row(2)?, [(1, 1.), (3, 1.)]);
        assert_eq!(snapshot.history().row(2)?, [(0, 1.), (3, 2.)]);
        assert!(snapshot.related.get().is_none());
        let all = dir.path().join("all.csv");
        let path = dir.path().join("short.csv");
        snapshot.candidates_csv(&all)?;
        let table = snapshot.co_purchase_cosines()?;
        assert_eq!(*table, snapshot.history().presence_cosines(64)?);
        let mask = CsrMatrix::from_triplets(3, 4, [(2, 3, 5.), (2, 1, 9.), (1, 2, -1.)])?;
        assert!(snapshot.shortlist_csv(&path, &mask.transpose()?).is_err());
        assert!(!path.exists());
        snapshot.shortlist_csv(&path, &mask)?;
        assert!(std::ptr::eq(table, snapshot.co_purchase_cosines()?));
        let full = rows(&all)?;
        assert_eq!(rows(&path)?, [6, 9, 11].map(|i| full[i].clone()));
        assert!(snapshot.shortlist_csv(&path, &labels).is_err());
        Ok(())
    }
}
