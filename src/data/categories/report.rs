use super::{Counts, Frequencies, MAX_HASH_BUCKETS};
use crate::{
    Schema,
    data::{Rows, source_recipe},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{cmp::Reverse, fmt, path::Path};

/// Exact levels and their distinct, trimmed UTF-8 key bytes, before pooling.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct VocabularySize {
    pub levels: usize,
    pub key_bytes: usize,
}

/// Before rare-level pooling; only exact encodings use the shared budget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum VocabularyEncoding {
    Exact {
        #[serde(flatten)]
        size: VocabularySize,
    },
    Hashed {
        configured_buckets: usize,
        occupied_buckets: usize,
    },
}

/// Counts for one input in schema order. These summaries contain no raw keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VocabularyColumn {
    pub name: String,
    pub missing_rows: u64,
    /// Distinct exact levels or occupied buckets below `min_frequency`.
    pub below_min_frequency: usize,
    #[serde(flatten)]
    pub encoding: VocabularyEncoding,
}

/// Training vocabulary before any preprocessing pool or network is fitted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VocabularyReport {
    /// Number of fully counted data records, excluding the header.
    pub rows: u64,
    pub min_frequency: u32,
    pub exact: VocabularySize,
    pub limits: VocabularySize,
    pub configured_hash_buckets: usize,
    pub occupied_hash_buckets: usize,
    pub hash_bucket_limit: usize,
    pub columns: Vec<VocabularyColumn>,
}

impl VocabularyReport {
    /// Check the training file in a YAML or TOML recipe. The `validation`
    /// path can be absent or refer to a file that is not yet available.
    pub fn from_recipe(path: &Path) -> Result<Self> {
        let config = source_recipe::load(path)?;
        config.validate()?;
        vocabulary_csv(&config.schema, &config.data.train)
    }
}

/// The exact allowance that admitting the next level would exceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VocabularyBound {
    Levels,
    KeyBytes,
    Both,
}

/// An exact column's contribution to the consumed allowance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VocabularyContribution {
    pub name: String,
    #[serde(flatten)]
    pub size: VocabularySize,
}

/// Downcast a vocabulary, inspection or fitting error to access the
/// accepted prefix. The offending key was never retained.
#[derive(Debug, Serialize)]
pub struct VocabularyBudgetExceeded {
    /// Includes accepted cells to the left of `feature` in schema order on
    /// `row`. Its `rows` field counts only fully counted records.
    pub partial: VocabularyReport,
    /// One-based data record where counting stopped, excluding the header.
    pub row: u64,
    pub feature: String,
    pub attempted: VocabularySize,
    pub exceeded: VocabularyBound,
    /// Up to three exact columns, largest first, breaking ties by schema order.
    pub largest_by_levels: Vec<VocabularyContribution>,
    /// The same ranking by stored key bytes.
    pub largest_by_key_bytes: Vec<VocabularyContribution>,
}

impl fmt::Display for VocabularyBudgetExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bound = match self.exceeded {
            VocabularyBound::Levels => "the exact level limit",
            VocabularyBound::KeyBytes => "the exact UTF-8 key byte limit",
            VocabularyBound::Both => "both exact limits",
        };
        let limits = self.partial.limits;
        write!(
            f,
            "training vocabulary exceeds {bound} at data row {}, feature {:?}: \
             attempted {}/{} levels and {}/{} key bytes",
            self.row,
            self.feature,
            self.attempted.levels,
            limits.levels,
            self.attempted.key_bytes,
            limits.key_bytes
        )?;
        for (label, contributors) in [
            ("levels", &self.largest_by_levels),
            ("key bytes", &self.largest_by_key_bytes),
        ] {
            write!(f, "; top exact columns by {label} before stopping:")?;
            for item in contributors {
                write!(
                    f,
                    " {:?} ({} levels, {} bytes)",
                    item.name, item.size.levels, item.size.key_bytes
                )?;
            }
        }
        write!(f, "; use describe --vocabulary for the partial counts")?;
        let hash_room = self.partial.hash_bucket_limit - self.partial.configured_hash_buckets;
        if hash_room > 0 {
            write!(
                f,
                "; if hashing fits this input, set schema.hash_buckets to include {{{:?}: {}}}",
                self.feature,
                hash_room.min(256)
            )?;
        } else {
            write!(
                f,
                "; all hash buckets are assigned; reduce an existing count before hashing {:?}",
                self.feature
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for VocabularyBudgetExceeded {}

/// Count the vocabulary of a labeled training file before fitting.
///
/// The same bounded counter is used by training and [`crate::data::describe_csv`].
/// On overflow, downcast the error to [`VocabularyBudgetExceeded`].
pub fn vocabulary_csv(schema: &Schema, path: &Path) -> Result<VocabularyReport> {
    schema.validate()?;
    let mut rows = Rows::create(path, schema, true, false, None).context("training header")?;
    let mut counts = Counts::new(schema);
    while let Some(row) = rows.next().context("training CSV")? {
        counts.observe(row.categories())?;
    }
    ensure!(rows.count > 0, "empty training data");
    Ok(counts.report(None))
}

// For hashed inputs, empty buckets must not count as rare levels.
fn summarize(counts: impl Iterator<Item = u64>, minimum: u32) -> (u64, usize, usize) {
    let (mut observed, mut occupied, mut below) = (0, 0, 0);
    for n in counts.filter(|&n| n != 0) {
        observed += n;
        occupied += 1;
        below += usize::from(n < u64::from(minimum));
    }
    (observed, occupied, below)
}

fn largest(
    columns: &[VocabularyColumn],
    measure: impl Fn(VocabularySize) -> usize,
) -> Vec<VocabularyContribution> {
    let mut sizes: Vec<_> = columns
        .iter()
        .filter_map(|column| match column.encoding {
            VocabularyEncoding::Exact { size } if measure(size) != 0 => Some((&column.name, size)),
            _ => None,
        })
        .collect();
    sizes.sort_by_key(|(_, size)| Reverse(measure(*size)));
    sizes
        .into_iter()
        .take(3)
        .map(|(name, size)| VocabularyContribution {
            name: name.clone(),
            size,
        })
        .collect()
}

impl Counts<'_> {
    fn report(&self, stop: Option<usize>) -> VocabularyReport {
        let min_frequency = self.schema.min_frequency.unwrap_or(1);
        let columns: Vec<_> = self
            .columns
            .iter()
            .zip(&self.schema.categorical)
            .enumerate()
            .map(|(index, (counts, name))| {
                let (encoding, observed, below) = match counts {
                    Frequencies::Exact(map) => {
                        let (observed, levels, below) =
                            summarize(map.values().copied(), min_frequency);
                        let size = VocabularySize {
                            levels,
                            key_bytes: map.keys().map(String::len).sum(),
                        };
                        (VocabularyEncoding::Exact { size }, observed, below)
                    }
                    Frequencies::Hashed(buckets) => {
                        let (observed, occupied_buckets, below) =
                            summarize(buckets.iter().copied(), min_frequency);
                        let encoding = VocabularyEncoding::Hashed {
                            configured_buckets: buckets.len(),
                            occupied_buckets,
                        };
                        (encoding, observed, below)
                    }
                };
                let visited = self.rows + u64::from(stop.is_some_and(|i| index < i));
                VocabularyColumn {
                    name: name.clone(),
                    missing_rows: visited - observed,
                    below_min_frequency: below,
                    encoding,
                }
            })
            .collect();
        let occupied_hash_buckets = columns
            .iter()
            .map(|column| match column.encoding {
                VocabularyEncoding::Hashed {
                    occupied_buckets, ..
                } => occupied_buckets,
                VocabularyEncoding::Exact { .. } => 0,
            })
            .sum();
        VocabularyReport {
            rows: self.rows,
            min_frequency,
            exact: self.budget,
            limits: VocabularySize::LIMITS,
            configured_hash_buckets: self.schema.hash_buckets.values().sum(),
            occupied_hash_buckets,
            hash_bucket_limit: MAX_HASH_BUCKETS,
            columns,
        }
    }

    pub(super) fn exceeded(
        &self,
        index: usize,
        attempted: VocabularySize,
    ) -> VocabularyBudgetExceeded {
        let partial = self.report(Some(index));
        let limits = partial.limits;
        let exceeded = if attempted.levels <= limits.levels {
            VocabularyBound::KeyBytes
        } else if attempted.key_bytes <= limits.key_bytes {
            VocabularyBound::Levels
        } else {
            VocabularyBound::Both
        };
        VocabularyBudgetExceeded {
            row: self.rows + 1,
            feature: self.schema.categorical[index].clone(),
            attempted,
            exceeded,
            largest_by_levels: largest(&partial.columns, |size| size.levels),
            largest_by_key_bytes: largest(&partial.columns, |size| size.key_bytes),
            partial,
        }
    }
}
