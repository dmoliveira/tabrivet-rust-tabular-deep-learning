//! Replay the whole search using the original split files. Dense per-history
//! histograms here are independent of the production packed suffix tree.
use super::{CLASSES, DATA, Probabilities, QUERIES, SEEDS, Study, TRAIN, WEIGHTS, digest};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const STRENGTHS: [u32; 6] = [1, 17, 50, 100, 200, 500];
const DEPTH: usize = 5;
type Counts = [u32; CLASSES];

pub(super) fn inputs() -> Result<Vec<String>> {
    ["next.yaml", "train.csv", "validation.csv", "sections.csv"]
        .map(|file| digest(&Path::new(DATA).join(file)))
        .into_iter()
        .collect()
}

pub(super) struct Visitor {
    pub history: [u8; DEPTH],
    pub truth: usize,
}

impl Visitor {
    fn suffix(&self, depth: usize) -> &[u8] {
        &self.history[DEPTH - depth..]
    }

    pub(super) fn stays(&self) -> bool {
        self.truth == self.history[DEPTH - 1] as usize
    }
}

pub(super) fn visitors(split: &str, rows: usize) -> Result<Vec<Visitor>> {
    let mut reader = csv::Reader::from_path(Path::new(DATA).join(split))?;
    ensure!(reader.headers()?.iter().eq([
        "lag5",
        "lag4",
        "lag3",
        "lag2",
        "lag1",
        "distinct",
        "switches",
        "streak",
        "last_count",
        "next",
    ]));
    let mut result = Vec::with_capacity(rows);
    for row in reader.deserialize::<[u8; 10]>() {
        let [a, b, c, d, e, _, _, _, _, y] = row?;
        ensure!([a, b, c, d, e, y].iter().all(|&x| usize::from(x) < CLASSES));
        result.push(Visitor {
            history: [a, b, c, d, e],
            truth: y.into(),
        });
    }
    ensure!(result.len() == rows, "wrong number of visitors in {split}");
    Ok(result)
}

pub(super) fn names() -> Result<Vec<String>> {
    let mut names = vec![];
    for row in csv::Reader::from_path(Path::new(DATA).join("sections.csv"))?.deserialize() {
        let (id, name): (usize, String) = row?;
        ensure!(id == names.len());
        names.push(name);
    }
    ensure!(names.len() == CLASSES);
    Ok(names)
}

#[derive(Default, Serialize, Deserialize, Clone, Copy)]
pub(in crate::compare) struct Metrics {
    pub rows: usize,
    /// Index 0 = first slot, index 1 = first three slots.
    pub hits: [usize; 2],
    pub helped: [usize; 2],
    pub hurt: [usize; 2],
    pub log_loss: f64,
    pub brier: f64,
}

impl Metrics {
    fn push(&mut self, hit: [bool; 2], base: [bool; 2], loss: f64, brier: f64) {
        self.rows += 1;
        self.log_loss += loss;
        self.brier += brier;
        for k in 0..2 {
            self.hits[k] += usize::from(hit[k]);
            self.helped[k] += usize::from(hit[k] && !base[k]);
            self.hurt[k] += usize::from(base[k] && !hit[k]);
        }
    }

    fn matches(self, other: Self) -> bool {
        self.rows == other.rows
            && self.hits == other.hits
            && self.helped == other.helped
            && self.hurt == other.hurt
            && (self.log_loss - other.log_loss).abs() < 1e-12
            && (self.brier - other.brier).abs() < 1e-12
    }
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Outcome {
    /// All visitors, then repeated sections, then switches.
    pub groups: [Metrics; 3],
    pub probabilities_sha256: String,
}

impl Outcome {
    pub(super) fn check(&self, expected: &Self) -> Result<()> {
        ensure!(
            self.probabilities_sha256 == expected.probabilities_sha256
                && self
                    .groups
                    .iter()
                    .zip(expected.groups)
                    .all(|(a, b)| a.matches(b)),
            "prediction stream or scores changed"
        );
        Ok(())
    }
}

fn hits(p: &Probabilities, y: usize) -> [bool; 2] {
    let ahead = p
        .iter()
        .enumerate()
        .filter(|&(i, &x)| x > p[y] || (x == p[y] && i < y))
        .count();
    [ahead == 0, ahead < 3]
}

pub(super) fn hash(rows: &[Probabilities]) -> String {
    let mut sha = Sha256::new();
    let mut bytes = [0; CLASSES * 8];
    for row in rows {
        for (out, x) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(row) {
            *out = x.to_le_bytes();
        }
        sha.update(bytes);
    }
    hex::encode(sha.finalize())
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Rule {
    pub order: usize,
    pub strength: u32,
    pub quality: Outcome,
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub(in crate::compare) struct Size {
    pub contexts: [usize; DEPTH + 1],
    pub nonzeros: [usize; DEPTH + 1],
    pub matched: [usize; DEPTH + 1],
}

impl Size {
    pub(super) fn packed_bytes(&self, order: usize) -> usize {
        let n = self.contexts[..=order].iter().sum::<usize>();
        let edges = self.nonzeros[..=order].iter().sum::<usize>();
        8 * (n + 1) + n - 1 + 5 * edges
    }
}

pub(super) struct Data {
    table: HashMap<Vec<u8>, Counts>,
    validation: Vec<Visitor>,
    pub size: Size,
}

impl Data {
    pub fn read() -> Result<Self> {
        let mut table: HashMap<Vec<u8>, Counts> = HashMap::new();
        let mut size = Size::default();
        for v in visitors("train.csv", TRAIN)? {
            for d in 0..=DEPTH {
                let key = v.suffix(d);
                let row = match table.get_mut(key) {
                    Some(row) => row,
                    None => {
                        size.contexts[d] += 1;
                        table.entry(key.to_vec()).or_default()
                    }
                };
                size.nonzeros[d] += usize::from(row[v.truth] == 0);
                row[v.truth] += 1;
            }
        }
        let validation = visitors("validation.csv", QUERIES)?;
        for v in &validation {
            let d = (1..=DEPTH)
                .rev()
                .find(|&d| table.contains_key(v.suffix(d)))
                .unwrap_or(0);
            size.matched[d] += 1;
        }
        Ok(Self {
            table,
            validation,
            size,
        })
    }

    pub fn examples(&self) -> Result<Value> {
        let names = names()?;
        let examples = [91, 24, 2409, 1].map(|row| {
            let v = &self.validation[row - 1];
            let levels: Vec<_> = (0..=DEPTH)
                .map(|d| {
                    let counts = self.table.get(v.suffix(d)).copied().unwrap_or_default();
                    json!({"counts": counts, "support": counts.iter().sum::<u32>()})
                })
                .collect();
            json!({"row": row, "history": v.history, "truth": v.truth, "levels": levels})
        });
        Ok(json!({"names": names, "examples": examples}))
    }

    fn predict(&self, order: usize, strength: u32) -> Vec<Probabilities> {
        let prior = self.table[&[][..]].map(|n| (f64::from(n) + 1.) / (TRAIN + CLASSES) as f64);
        let strength = f64::from(strength);
        self.validation
            .iter()
            .map(|v| {
                let mut p = prior;
                for d in 1..=order {
                    let Some(counts) = self.table.get(v.suffix(d)) else {
                        break;
                    };
                    let total = f64::from(counts.iter().sum::<u32>()) + strength;
                    for (x, &n) in p.iter_mut().zip(counts) {
                        *x = (f64::from(n) + strength * *x) / total;
                    }
                }
                p
            })
            .collect()
    }

    pub fn score(
        &self,
        rows: &[Probabilities],
        network: Option<&[Probabilities]>,
        tolerance: f64,
    ) -> Result<Outcome> {
        score(&self.validation, rows, network, tolerance)
    }
}

pub(super) fn score(
    validation: &[Visitor],
    rows: &[Probabilities],
    network: Option<&[Probabilities]>,
    tolerance: f64,
) -> Result<Outcome> {
    ensure!(
        validation.len() == QUERIES
            && rows.len() == QUERIES
            && network.is_none_or(|n| n.len() == QUERIES)
    );
    let mut groups = [Metrics::default(); 3];
    for (i, (v, p)) in validation.iter().zip(rows).enumerate() {
        let y = v.truth;
        ensure!(
            p[y] > 0.
                && p.iter().all(|x| (0.0..=1.).contains(x))
                && (p.iter().sum::<f64>() - 1.).abs() < tolerance,
            "invalid distribution on row {}",
            i + 1
        );
        let hit = hits(p, y);
        let base = network.map_or(hit, |n| hits(&n[i], y));
        let loss = -p[y].ln();
        let brier = p
            .iter()
            .enumerate()
            .map(|(j, x)| (x - f64::from(j == y)).powi(2))
            .sum();
        for group in [0, if v.stays() { 1 } else { 2 }] {
            groups[group].push(hit, base, loss, brier);
        }
    }
    for group in &mut groups {
        ensure!(group.rows != 0);
        group.log_loss /= group.rows as f64;
        group.brier /= group.rows as f64;
    }
    Ok(Outcome {
        groups,
        probabilities_sha256: hash(rows),
    })
}

impl Data {
    pub fn grid(&self) -> Result<(Vec<Rule>, usize, Vec<Probabilities>)> {
        let mut grid = vec![];
        let mut best = (f64::INFINITY, 0, vec![]);
        for order in 0..=DEPTH {
            for strength in STRENGTHS {
                if order == 0 && strength != 100 {
                    continue;
                }
                let predictions = self.predict(order, strength);
                let quality = self.score(&predictions, None, 1e-12)?;
                if quality.groups[0].log_loss < best.0 {
                    best = (quality.groups[0].log_loss, grid.len(), predictions);
                }
                grid.push(Rule {
                    order,
                    strength,
                    quality,
                });
            }
        }
        Ok((grid, best.1, best.2))
    }

    pub fn sweep(
        &self,
        network: &[Probabilities],
        history: &[Probabilities],
    ) -> Result<Vec<Outcome>> {
        ensure!(network.len() == QUERIES && history.len() == QUERIES);
        WEIGHTS
            .into_iter()
            .map(|w| {
                let rows = network
                    .iter()
                    .zip(history)
                    .map(|(p, q)| std::array::from_fn(|j| (1. - w) * p[j] + w * q[j]))
                    .collect::<Vec<_>>();
                self.score(&rows, Some(network), 1e-12)
            })
            .collect()
    }
}

impl Study {
    pub(super) fn choose_weight(&self) -> Result<usize> {
        ensure!(
            self.fits.len() == SEEDS.len()
                && self.fits.iter().all(|f| f.sweep.len() == WEIGHTS.len())
        );
        (0..WEIGHTS.len())
            .min_by(|&a, &b| self.mean_loss(a).total_cmp(&self.mean_loss(b)))
            .context("empty blend sweep")
    }

    pub fn mean_loss(&self, i: usize) -> f64 {
        self.fits
            .iter()
            .map(|f| f.sweep[i].groups[0].log_loss)
            .sum::<f64>()
            / SEEDS.len() as f64
    }
}
