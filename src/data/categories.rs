//! Bounded training-only vocabularies. A one-hot column selects one learned
//! column of the input projection. Unseen levels or buckets add no random projection.
mod hash;
use crate::{Schema, config::MAX_HASH_BUCKETS};
use anyhow::{Result, ensure};
pub(super) use hash::bucket;
pub use hash::category_bucket;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const MAX_LEVELS: usize = 4096;
const MAX_BYTES: usize = 256 * 1024;
const MISSING: usize = 0;
const RARE: usize = 1;
const FIRST: usize = 2;
// Even a maximally occupied mixed schema fits the packed row format,
// which reserves u16::MAX for unseen inputs.
const _: () = assert!(
    MAX_LEVELS
        + MAX_HASH_BUCKETS
        + 2 * crate::config::MAX_FEATURES
        + crate::config::MAX_PIECEWISE_BINS
        <= u16::MAX as usize
);

pub(super) fn missing(s: &str) -> bool {
    s.is_empty() || s.eq_ignore_ascii_case("NA") || s.eq_ignore_ascii_case("null")
}

#[derive(Default)]
struct Budget {
    levels: usize,
    bytes: usize,
}

pub(crate) fn validate_value(value: &str) -> Result<()> {
    ensure!(
        value.len() <= 256 && !value.contains(char::is_control),
        "category must contain at most 256 bytes and no control characters"
    );
    Ok(())
}

impl Budget {
    fn add(&mut self, value: &str) -> Result<()> {
        validate_value(value)?;
        self.levels += 1;
        self.bytes += value.len();
        ensure!(
            self.levels <= MAX_LEVELS && self.bytes <= MAX_BYTES,
            "training vocabulary exceeds 4096 levels or 256 KiB; try schema.hash_buckets on a high-cardinality column"
        );
        Ok(())
    }
}

pub(super) enum Frequencies {
    Exact(BTreeMap<String, u64>),
    Hashed(Vec<u64>),
}

pub(super) struct Counts {
    budget: Budget,
    columns: Vec<Frequencies>,
}

impl Counts {
    pub fn new(schema: &Schema) -> Self {
        Self {
            budget: Budget::default(),
            columns: schema
                .categorical
                .iter()
                .map(|name| match schema.hash_buckets.get(name) {
                    Some(&n) => Frequencies::Hashed(vec![0; n]),
                    None => Frequencies::Exact(BTreeMap::new()),
                })
                .collect(),
        }
    }

    pub fn observe<'a>(&mut self, values: impl Iterator<Item = &'a str>) -> Result<()> {
        for (counts, value) in self.columns.iter_mut().zip(values) {
            if missing(value) {
                continue;
            }
            match counts {
                Frequencies::Exact(map) => {
                    if let Some(count) = map.get_mut(value) {
                        *count += 1;
                    } else {
                        self.budget.add(value)?;
                        map.insert(value.to_owned(), 1);
                    }
                }
                Frequencies::Hashed(histogram) => {
                    let index = bucket(value, histogram.len());
                    histogram[index] += 1;
                }
            }
        }
        Ok(())
    }

    pub fn into_columns(self) -> Vec<Frequencies> {
        self.columns
    }

    pub fn finish(self, minimum: u32) -> Vec<Vocabulary> {
        self.into_columns()
            .into_iter()
            .map(|counts| {
                let mut width = FIRST;
                let mut slot = |count| {
                    if count < u64::from(minimum) {
                        RARE
                    } else {
                        width += 1;
                        width - 1
                    }
                };
                let (levels, hash_ids) = match counts {
                    Frequencies::Exact(map) => (
                        map.into_iter().map(|(name, n)| (name, slot(n))).collect(),
                        Vec::new(),
                    ),
                    Frequencies::Hashed(counts) => (
                        BTreeMap::new(),
                        counts
                            .into_iter()
                            .map(|n| if n == 0 { 0 } else { slot(n) as u16 })
                            .collect(),
                    ),
                };
                Vocabulary {
                    levels,
                    width,
                    hash_ids,
                }
            })
            .collect()
    }
}

/// Fitted projection slots. Zero denotes missing and one denotes rare.
/// Exact levels use UTF-8 order. Hashed columns use numeric bucket order
/// and retain no original category strings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vocabulary {
    levels: BTreeMap<String, usize>,
    pub(crate) width: usize,
    // Empty for exact columns. A nonmissing token can never use slot 0,
    // so a zero in this table denotes a bucket absent from training.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    hash_ids: Vec<u16>,
}

impl Vocabulary {
    /// Exact observed values, including pooled levels. Empty for a hashed column.
    pub fn levels(&self) -> impl ExactSizeIterator<Item = &str> {
        self.levels.keys().map(String::as_str)
    }

    /// Number of distinct training levels or occupied buckets before
    /// rare-level pooling, excluding missing values.
    pub fn observed_levels(&self) -> usize {
        self.levels.len() + self.hash_ids.iter().filter(|&&id| id != 0).count()
    }

    /// Number of encoded channels, including the missing and rare slots.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of hash buckets requested for this column, or `None` for exact lookup.
    pub fn hash_buckets(&self) -> Option<usize> {
        (!self.hash_ids.is_empty()).then_some(self.hash_ids.len())
    }

    /// Zero-based [`category_bucket`] before pooling, even for an unseen
    /// bucket. Returns `None` for missing or invalid values or an exact column.
    pub fn bucket(&self, value: &str) -> Option<usize> {
        category_bucket(value, self.hash_buckets()?).ok().flatten()
    }

    /// A slot relative to the start of this column's block. `None` denotes
    /// an unseen level or bucket, or an invalid value. Two valid values in the
    /// same bucket always have the same slot, even if only one was observed.
    pub fn id(&self, value: Option<&str>) -> Option<usize> {
        if !self.hash_ids.is_empty()
            && let Some(s) = value
        {
            validate_value(s.trim()).ok()?;
        }
        self.slot(value)
    }

    // CSV and SDK rows have already validated the raw hashed fields.
    pub(super) fn slot(&self, value: Option<&str>) -> Option<usize> {
        match value.map(str::trim) {
            None => Some(MISSING),
            Some(s) if missing(s) => Some(MISSING),
            Some(s) if self.hash_ids.is_empty() => self.levels.get(s).copied(),
            Some(s) => {
                let id = self.hash_ids[bucket(s, self.hash_ids.len())];
                (id != 0).then_some(usize::from(id))
            }
        }
    }

    pub(super) fn validate_all(vocabularies: &[Self], schema: &Schema) -> Result<()> {
        let mut budget = Budget::default();
        for (vocab, name) in vocabularies.iter().zip(&schema.categorical) {
            ensure!(
                vocab.hash_buckets() == schema.hash_buckets.get(name).copied()
                    && (vocab.hash_ids.is_empty() || vocab.levels.is_empty()),
                "mismatched category encoding for {name}"
            );
            let mut next = FIRST;
            for (name, &id) in &vocab.levels {
                budget.add(name)?;
                ensure!(
                    name.trim() == name && !missing(name),
                    "invalid category name"
                );
                if id != RARE {
                    ensure!(id == next, "invalid category index");
                    next += 1;
                }
            }
            for &id in &vocab.hash_ids {
                if id == 0 {
                    continue;
                }
                if usize::from(id) == RARE {
                    ensure!(schema.min_frequency.unwrap_or(1) > 1, "invalid rare bucket");
                } else {
                    ensure!(usize::from(id) == next, "invalid bucket index");
                    next += 1;
                }
            }
            ensure!(vocab.width == next, "invalid category width");
        }
        Ok(())
    }
}
