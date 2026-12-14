//! Bounded training-only vocabularies. A one-hot column selects one learned
//! column of the input projection. Unseen values add no random projection.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const MAX_LEVELS: usize = 4096;
const MAX_BYTES: usize = 256 * 1024;
const MISSING: usize = 0;
const RARE: usize = 1;
const FIRST: usize = 2;

pub(super) fn missing(s: &str) -> bool {
    s.is_empty() || s.eq_ignore_ascii_case("NA") || s.eq_ignore_ascii_case("null")
}

#[derive(Default)]
struct Budget {
    levels: usize,
    bytes: usize,
}

impl Budget {
    fn add(&mut self, value: &str) -> Result<()> {
        ensure!(
            value.len() <= 256 && !value.contains(char::is_control),
            "category must contain at most 256 bytes and no control characters"
        );
        self.levels += 1;
        self.bytes += value.len();
        ensure!(
            self.levels <= MAX_LEVELS && self.bytes <= MAX_BYTES,
            "training vocabulary exceeds 4096 levels or 256 KiB; pool high-cardinality columns before training"
        );
        Ok(())
    }
}

pub(super) struct Counts {
    budget: Budget,
    columns: Vec<BTreeMap<String, u64>>,
}

impl Counts {
    pub fn new(n: usize) -> Self {
        Self {
            budget: Budget::default(),
            columns: vec![BTreeMap::new(); n],
        }
    }

    pub fn observe<'a>(&mut self, values: impl Iterator<Item = &'a str>) -> Result<()> {
        for (counts, value) in self.columns.iter_mut().zip(values) {
            if !missing(value) {
                if let Some(count) = counts.get_mut(value) {
                    *count += 1;
                } else {
                    self.budget.add(value)?;
                    counts.insert(value.to_owned(), 1);
                }
            }
        }
        Ok(())
    }

    pub fn into_columns(self) -> Vec<BTreeMap<String, u64>> {
        self.columns
    }

    pub fn finish(self, minimum: u32) -> Vec<Vocabulary> {
        self.into_columns()
            .into_iter()
            .map(|counts| {
                let mut width = FIRST;
                let levels = counts
                    .into_iter()
                    .map(|(name, count)| {
                        let id = if count < u64::from(minimum) {
                            RARE
                        } else {
                            width += 1;
                            width - 1
                        };
                        (name, id)
                    })
                    .collect();
                Vocabulary { levels, width }
            })
            .collect()
    }
}

/// Fitted levels in stable UTF-8 order. Zero denotes missing and one denotes rare.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vocabulary {
    levels: BTreeMap<String, usize>,
    pub(crate) width: usize,
}

impl Vocabulary {
    /// Distinct observed values (including pooled levels) in stable text order.
    pub fn levels(&self) -> impl ExactSizeIterator<Item = &str> {
        self.levels.keys().map(String::as_str)
    }

    /// None denotes an unseen level, represented by an all-zero input.
    pub fn id(&self, value: Option<&str>) -> Option<usize> {
        match value.map(str::trim) {
            Some(s) if !missing(s) => self.levels.get(s).copied(),
            _ => Some(MISSING),
        }
    }

    pub(super) fn validate_all(vocabularies: &[Self]) -> Result<()> {
        let mut budget = Budget::default();
        for vocab in vocabularies {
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
            ensure!(vocab.width == next, "invalid category width");
        }
        Ok(())
    }
}
