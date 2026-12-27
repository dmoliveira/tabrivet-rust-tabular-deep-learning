use super::{Record, Schema, categories};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Training support and comparison counts for an ordered pair. Missing
/// takes precedence over unknown. No category values are retained here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CategoryPair {
    pub left: String,
    pub right: String,
    pub uses_hash_buckets: bool,
    pub train_complete: u64,
    pub train_distinct: usize,
    pub comparison_rows: u64,
    pub missing: u64,
    pub unknown_constituent: u64,
    pub new_pair_known_levels: u64,
}

/// Comparison rows with any new complete tuple, counted once across pairs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PairShift {
    pub novel_rows: u64,
    pub pairs: Vec<CategoryPair>,
}

#[derive(Clone, Copy)]
enum Code {
    Missing,
    Unknown,
    Known(usize),
}

enum Codes {
    Exact(BTreeMap<String, usize>),
    Buckets(Vec<bool>),
}

impl Codes {
    fn lookup(&mut self, s: &str, train: bool) -> Code {
        if categories::missing(s) {
            return Code::Missing;
        }
        match self {
            Self::Exact(map) => {
                if let Some(&id) = map.get(s) {
                    Code::Known(id)
                } else if train {
                    let id = map.len();
                    map.insert(s.to_owned(), id);
                    Code::Known(id)
                } else {
                    Code::Unknown
                }
            }
            Self::Buckets(occupied) => {
                let i = categories::bucket(s, occupied.len());
                occupied[i] |= train;
                if occupied[i] {
                    Code::Known(i)
                } else {
                    Code::Unknown
                }
            }
        }
    }
}

struct Pair {
    indices: (usize, usize),
    support: BTreeSet<(usize, usize)>,
    counts: CategoryPair,
}

pub(super) struct Index {
    columns: Vec<Option<Codes>>,
    codes: Vec<Code>,
    pairs: Vec<Pair>,
    novel: u64,
    distinct: usize,
}

impl Index {
    pub fn new(schema: &Schema, requested: &[(&str, &str)]) -> Result<Option<Self>> {
        if requested.is_empty() {
            return Ok(None);
        }
        ensure!(requested.len() <= 64, "at most 64 category pairs");
        let mut columns: Vec<_> = schema.categorical.iter().map(|_| None).collect();
        let mut seen = BTreeSet::new();
        let mut pairs = Vec::new();
        for &(left, right) in requested {
            let mut index = |name: &str| -> Result<usize> {
                let i = schema
                    .categorical
                    .iter()
                    .position(|s| s == name)
                    .context("expected categorical input in pair")?;
                columns[i].get_or_insert_with(|| match schema.hash_buckets.get(name) {
                    Some(&n) => Codes::Buckets(vec![false; n]),
                    None => Codes::Exact(BTreeMap::new()),
                });
                Ok(i)
            };
            let (i, j) = (index(left)?, index(right)?);
            ensure!(
                i != j && seen.insert((i.min(j), i.max(j))),
                "repeated column or duplicate category pair"
            );
            pairs.push(Pair {
                indices: (i, j),
                support: BTreeSet::new(),
                counts: CategoryPair {
                    left: left.into(),
                    right: right.into(),
                    uses_hash_buckets: schema.hash_buckets.contains_key(left)
                        || schema.hash_buckets.contains_key(right),
                    train_complete: 0,
                    train_distinct: 0,
                    comparison_rows: 0,
                    missing: 0,
                    unknown_constituent: 0,
                    new_pair_known_levels: 0,
                },
            });
        }
        Ok(Some(Self {
            codes: vec![Code::Missing; columns.len()],
            columns,
            pairs,
            novel: 0,
            distinct: 0,
        }))
    }

    pub fn observe(&mut self, row: &Record<'_>, train: bool) -> Result<()> {
        for ((column, code), s) in self
            .columns
            .iter_mut()
            .zip(&mut self.codes)
            .zip(row.categories())
        {
            if let Some(column) = column {
                *code = column.lookup(s, train);
            }
        }
        let mut novel = false;
        for pair in &mut self.pairs {
            let (i, j) = pair.indices;
            let counts = &mut pair.counts;
            let codes = (self.codes[i], self.codes[j]);
            if train {
                if let (Code::Known(a), Code::Known(b)) = codes {
                    counts.train_complete += 1;
                    if pair.support.insert((a, b)) {
                        self.distinct += 1;
                        ensure!(
                            self.distinct <= 262_144,
                            "category pair index exceeds 262144 distinct tuples"
                        );
                        counts.train_distinct += 1;
                    }
                }
                continue;
            }
            counts.comparison_rows += 1;
            match codes {
                (Code::Missing, _) | (_, Code::Missing) => counts.missing += 1,
                (Code::Known(a), Code::Known(b)) => {
                    if !pair.support.contains(&(a, b)) {
                        counts.new_pair_known_levels += 1;
                        novel = true;
                    }
                }
                _ => {
                    counts.unknown_constituent += 1;
                    novel = true;
                }
            }
        }
        self.novel += u64::from(novel);
        Ok(())
    }
    pub fn finish(self) -> PairShift {
        PairShift {
            novel_rows: self.novel,
            pairs: self.pairs.into_iter().map(|p| p.counts).collect(),
        }
    }
}
