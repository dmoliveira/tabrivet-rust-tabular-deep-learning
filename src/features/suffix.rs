//! Sparse next-event counts. Traverse histories newest first so each parent
//! represents exactly the shorter history needed for backoff.
use crate::{ClassScore, model, ranking};
use anyhow::{Result, ensure};

mod batch;
mod builder;
mod csv;
mod storage;
pub use builder::SuffixBuilder;
pub use csv::SuffixSource;
#[cfg(test)]
mod tests;

pub(crate) const MAX_ORDER: usize = 16;

/// Which observations informed a next-event prediction?
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixMatch {
    /// Number of recent events in the longest training match. Zero means
    /// only the overall next-event frequencies were available.
    pub depth: usize,
    /// Training examples with this suffix, before smoothing.
    pub support: u32,
}

/// A variable-order next-event model for 2–256 event types. Build once
/// from training examples with [`SuffixBuilder`]. Share the frozen model
/// across workers and give each worker its own probability buffer.
///
/// A suffix is the last few events in a history. For example, the last
/// two events of `[2, 0, 1]` are `[0, 1]`. At each observed length we mix
/// the next-event counts with the prediction from the shorter suffix.
/// An unseen suffix keeps that shorter prediction unchanged.
///
/// ```
/// use tabrivet::features::{SuffixBuilder, SuffixMatch};
/// let mut training = SuffixBuilder::new(3, 2, 4096)?;
/// training.observe(&[2, 1], 0)?;
/// training.observe(&[2, 1], 0)?;
/// training.observe(&[0, 1], 2)?;
/// let model = training.finish()?;
/// let mut p = [0.; 3];
/// let matched = model.probabilities_into(&[1, 1], 3, &mut p)?;
/// assert_eq!(matched, SuffixMatch { depth: 1, support: 3 });
/// assert_eq!(p.as_slice(), model.probabilities(&[1], 3)?);
/// assert_eq!(model.top_k(&[2, 1], 3, 2)?[0].class, 0);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct SuffixModel {
    states: usize,
    order: usize,
    // Breadth-first numbering: child edge i leads to node i + 1.
    children: Vec<u32>,
    events: Vec<u8>,
    // Sparse rows of (next event, count), including the global row at 0.
    offsets: Vec<u32>,
    labels: Vec<u8>,
    counts: Vec<u32>,
    pub(crate) pool: model::Pool,
    source: Option<SuffixSource>,
}

fn check_ids(states: usize, history: &[u8]) -> Result<()> {
    ensure!(
        history.iter().all(|&v| usize::from(v) < states),
        "history event ID out of bounds"
    );
    Ok(())
}

impl SuffixModel {
    /// Number of possible next events, including unobserved classes.
    pub fn states(&self) -> usize {
        self.states
    }

    /// Maximum number of recent events used at prediction time.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Number of distinct training suffixes, including the empty suffix.
    pub fn contexts(&self) -> usize {
        self.events.len() + 1
    }

    /// Number of nonzero (suffix, next event) counts, including global counts.
    pub fn nonzeros(&self) -> usize {
        self.labels.len()
    }

    /// Logical size in bytes of both sparse tables. Excludes the model
    /// header, unused capacity, fit workspace and query buffers.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(self.children.as_slice())
            + self.events.len()
            + size_of_val(self.offsets.as_slice())
            + self.labels.len()
            + size_of_val(self.counts.as_slice())
    }

    fn child(&self, node: usize, id: u8) -> Option<usize> {
        let start = self.children[node] as usize;
        let end = self.children[node + 1] as usize;
        let index = self.events[start..end].binary_search(&id).ok()?;
        Some(start + index + 1)
    }

    fn row(&self, node: usize) -> impl Iterator<Item = (usize, u32)> + '_ {
        let range = self.offsets[node] as usize..self.offsets[node + 1] as usize;
        range.map(|i| (self.labels[i] as usize, self.counts[i]))
    }

    /// Raw next-event counts for this exact suffix (oldest first).
    /// `&[]` returns overall counts. Unseen suffixes give all zeros.
    pub fn counts(&self, suffix: &[u8]) -> Result<Vec<u32>> {
        ensure!(suffix.len() <= self.order, "suffix exceeds fitted order");
        check_ids(self.states, suffix)?;
        let mut counts = vec![0; self.states];
        let node = suffix
            .iter()
            .rev()
            .try_fold(0, |node, &id| self.child(node, id));
        if let Some(node) = node {
            for (class, n) in self.row(node) {
                counts[class] = n;
            }
        }
        Ok(counts)
    }

    /// Next-event probabilities in class ID order. Supply an oldest-first
    /// history, possibly empty. Only its last [`Self::order`] events affect
    /// prediction. Shorten the slice to try a lower order without refitting.
    ///
    /// Start with one extra count per class in the overall distribution.
    /// At each longer matched suffix, use `(count + strength × previous) /
    /// (support + strength)` for each class. Positive integer `strength`
    /// is the number of observations contributed by the shorter prediction.
    /// Choose it on validation data. Larger values shrink rare counts more.
    pub fn probabilities(&self, history: &[u8], strength: u32) -> Result<Vec<f64>> {
        let mut p = vec![0.; self.states];
        self.probabilities_into(history, strength, &mut p)?;
        Ok(p)
    }

    /// Like [`Self::probabilities`], reusing exactly `states()` output
    /// slots. Returns the depth and support of the last update. No heap
    /// allocations on success. Validation errors leave `out` untouched.
    pub fn probabilities_into(
        &self,
        history: &[u8],
        strength: u32,
        out: &mut [f64],
    ) -> Result<SuffixMatch> {
        ensure!(strength > 0, "suffix strength must be positive");
        ensure!(out.len() == self.states, "wrong probability buffer width");
        check_ids(self.states, history)?;
        Ok(self.score(history, strength, out))
    }

    fn score(&self, history: &[u8], strength: u32, out: &mut [f64]) -> SuffixMatch {
        // A uniform prior of total mass `states` gives one count per class.
        out.fill(1.);
        let mut matched = SuffixMatch {
            depth: 0,
            support: normalize(out, self.row(0), self.states as u32),
        };
        let mut node = 0;
        for &event in history.iter().rev().take(self.order) {
            let Some(child) = self.child(node, event) else {
                break;
            };
            node = child;
            for p in &mut *out {
                *p *= f64::from(strength);
            }
            matched.depth += 1;
            matched.support = normalize(out, self.row(node), strength);
        }
        matched
    }

    /// Highest-probability events, best first. Smaller IDs win ties.
    /// Probabilities retain their original mass over all event types.
    pub fn top_k(&self, history: &[u8], strength: u32, k: usize) -> Result<Vec<ClassScore>> {
        ensure!((1..=self.states).contains(&k), "expected k in 1..=states");
        let p = self.probabilities(history, strength)?;
        Ok(ranking::top_k(&p, k)?
            .into_iter()
            .map(|class| ClassScore {
                class,
                probability: p[class],
            })
            .collect())
    }
}

// `out` already holds the prior mass. Even at u32::MAX observations,
// positive integer strength and <=16 updates keep every class above 2^-562.
fn normalize(out: &mut [f64], counts: impl Iterator<Item = (usize, u32)>, strength: u32) -> u32 {
    let mut support = 0;
    for (class, n) in counts {
        support += n;
        out[class] += f64::from(n);
    }
    let total = f64::from(support) + f64::from(strength);
    for p in out {
        *p /= total;
    }
    support
}
