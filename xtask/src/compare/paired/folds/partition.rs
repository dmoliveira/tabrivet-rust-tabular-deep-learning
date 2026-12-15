//! An independent reference for the three small fixtures. Keep original
//! positions, use a linear scan of five loads, and reconstruct both CSVs.
use super::{K, SEED};
use crate::{compare::digest, install::sha256};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Clone, Copy)]
pub(super) struct Source {
    pub name: &'static str,
    pub recipe: &'static str,
    pub id: &'static str,
    rows: usize,
    groups: usize,
}

pub(super) const SOURCES: [Source; 3] = [
    Source {
        name: "cars",
        recipe: "ranking.yaml",
        id: "query",
        rows: 1152,
        groups: 32,
    },
    Source {
        name: "restaurants",
        recipe: "ranking.yaml",
        id: "diner",
        rows: 610,
        groups: 72,
    },
    Source {
        name: "motion",
        recipe: "classifier.yaml",
        id: "subject",
        rows: 5962,
        groups: 17,
    },
];

#[derive(Serialize, Deserialize, PartialEq, Eq)]
pub struct Counts {
    pub train_rows: usize,
    pub held_rows: usize,
    pub train_ids: usize,
    pub held_ids: usize,
    pub shared_ids: usize,
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
pub struct Split {
    pub grouped: Counts,
    pub shuffled: Counts,
    pub train_sha256: String,
    pub validation_sha256: String,
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
pub struct Audit {
    pub dataset: String,
    pub recipe_sha256: String,
    pub preview: Value,
    pub folds: Vec<Split>,
}

pub(super) struct Table {
    pub header: StringRecord,
    pub rows: Vec<StringRecord>,
    column: usize,
    pub grouped: Vec<usize>,
    pub shuffled: Vec<usize>,
}

// SplitMix64 stream, one draw per position in the ordered population.
fn draws() -> impl Iterator<Item = u64> {
    let mut state = SEED;
    std::iter::from_fn(move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let a = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let b = (a ^ (a >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Some(b ^ (b >> 31))
    })
}

impl Table {
    pub fn read(source: Source) -> Result<(Self, Audit)> {
        let base = Path::new("examples").join(source.name);
        let path = base.join("train.csv");
        let mut reader = csv::Reader::from_path(&path)?;
        let header = reader.headers()?.clone();
        let column = header
            .iter()
            .position(|s| s == source.id)
            .context("missing ID column")?;
        let rows = reader.into_records().collect::<csv::Result<Vec<_>>>()?;
        let mut groups = BTreeMap::<&str, Vec<usize>>::new();
        for (i, row) in rows.iter().enumerate() {
            groups.entry(&row[column]).or_default().push(i);
        }
        ensure!(rows.len() == source.rows && groups.len() == source.groups);
        let id_bytes: usize = groups.keys().map(|s| s.len()).sum();
        let mut lists: Vec<_> = groups.into_values().zip(draws()).collect();
        lists.sort_by_key(|(indices, draw)| (Reverse(indices.len()), *draw));
        let largest = lists[0].0.len();
        let mut grouped = vec![K; rows.len()];
        let mut loads = [0; K];
        for (indices, _) in lists {
            let id = (0..K).min_by_key(|&i| loads[i]).unwrap();
            loads[id] += indices.len();
            for i in indices {
                grouped[i] = id;
            }
        }
        let mut order: Vec<_> = draws().take(rows.len()).enumerate().collect();
        order.sort_by_key(|&(_, draw)| draw);
        let mut shuffled = vec![K; rows.len()];
        for (rank, (i, _)) in order.into_iter().enumerate() {
            shuffled[i] = rank % K;
        }
        let table = Self {
            header,
            rows,
            column,
            grouped,
            shuffled,
        };
        let mut folds = Vec::new();
        let mut sizes = Vec::new();
        for id in 0..K {
            let grouped = table.counts(&table.grouped, id);
            let shuffled = table.counts(&table.shuffled, id);
            ensure!(grouped.shared_ids == 0 && grouped.held_rows > 0);
            sizes.push(json!({"groups": grouped.held_ids, "rows": grouped.held_rows}));
            let [train, held] = table.csvs(&table.grouped, id)?;
            folds.push(Split {
                grouped,
                shuffled,
                train_sha256: sha256(&train[..])?,
                validation_sha256: sha256(&held[..])?,
            });
        }
        let preview = json!({
            "input": {"rows":source.rows,"groups":source.groups,"sha256":digest(&path)?},
            "id_bytes":id_bytes, "seed": SEED, "group": source.id,
            "folds": sizes, "largest_group": largest,
        });
        Ok((
            table,
            Audit {
                dataset: source.name.into(),
                recipe_sha256: digest(&base.join(source.recipe))?,
                preview,
                folds,
            },
        ))
    }

    fn counts(&self, assignment: &[usize], id: usize) -> Counts {
        let mut sets = [BTreeSet::new(), BTreeSet::new()];
        let mut held_rows = 0;
        for (row, &fold) in self.rows.iter().zip(assignment) {
            let held = usize::from(id == fold);
            sets[held].insert(&row[self.column]);
            held_rows += held;
        }
        Counts {
            train_rows: self.rows.len() - held_rows,
            held_rows,
            train_ids: sets[0].len(),
            held_ids: sets[1].len(),
            shared_ids: sets[0].intersection(&sets[1]).count(),
        }
    }

    pub fn csvs(&self, assignment: &[usize], id: usize) -> Result<[Vec<u8>; 2]> {
        let mut writers = [(); 2].map(|_| csv::Writer::from_writer(Vec::new()));
        for writer in &mut writers {
            writer.write_record(&self.header)?;
        }
        for (row, &fold) in self.rows.iter().zip(assignment) {
            writers[usize::from(id == fold)].write_record(row)?;
        }
        let [train, held] = writers;
        Ok([train.into_inner()?, held.into_inner()?])
    }
}
