//! Rebuild the design from the source CSVs, independently of the CLI. A
//! weight depends only on the fifth request and training frequencies.
use super::{super::matrix_path, K, Policy, WIDTH, digest};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write, fs, path::Path};

const SOURCE: &str = "examples/msnbc";
const N: usize = 172_530;
const COUNTS: [usize; K] = [
    29826, 18067, 5922, 13502, 4856, 12695, 15321, 21440, 5676, 5342, 3333, 9154, 7239, 17104,
    1941, 401, 711,
];
const HEADER: &str = "lag5,lag4,lag3,lag2,lag1,distinct,switches,streak,last_count,next";
const TRAIN: &str = "c6657d6683e6666340d51d831ffe5d69d502edba2495e75e74f3b21e429866a4";
const VALID: &str = "ddf133d0005cba8e2d682938ded8e0ff28c300ea8a549863c7f7472370033489";
const TEST: &str = "8d842d4085dfd0631a52ea91242d4122dd3cc889eb19488d15ee79ca971ef75c";
const RECIPE: &str = "fb5ad6854bd5ec3c25b563b62bffb30137569d12a42f39ac925a7c35c7a5f3d9";
const NAMES: &str = "8ce2a53d2451ae5637bc8fb5c27bd739cf9e31dac583cde690d7e868a9625e46";

pub(super) fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn read(name: &str, hash: &str) -> Result<String> {
    let text = fs::read_to_string(Path::new(SOURCE).join(name))?;
    ensure!(sha(text.as_bytes()) == hash, "changed MSNBC source: {name}");
    Ok(text)
}

pub(super) type Row = [u8; 10];

pub(super) struct Split {
    pub csv: String,
    pub rows: Vec<Row>,
}

impl Split {
    fn read(name: &str, hash: &str, count: usize) -> Result<Self> {
        let csv = read(name, hash)?;
        let mut lines = csv.lines();
        ensure!(lines.next() == Some(HEADER));
        let mut rows = Vec::with_capacity(count);
        for line in lines {
            let mut fields = line.split(',');
            let mut row = [0; 10];
            for cell in &mut row {
                *cell = fields.next().context("short row")?.parse::<u8>()?;
            }
            ensure!(fields.next().is_none() && row.iter().all(|&v| usize::from(v) < K));
            let path = &row[..5];
            let distinct = path
                .iter()
                .fold(0u32, |mask, &s| mask | (1 << s))
                .count_ones();
            let switches = path.windows(2).filter(|v| v[0] != v[1]).count();
            let streak = path.iter().rev().take_while(|&&v| v == row[4]).count();
            let repeats = path.iter().filter(|&&v| v == row[4]).count();
            ensure!(
                row[5..9] == [distinct as u8, switches as u8, streak as u8, repeats as u8],
                "history mismatch in {name}"
            );
            rows.push(row);
        }
        ensure!(rows.len() == count);
        Ok(Self { csv, rows })
    }

    pub fn labels(&self) -> Vec<f32> {
        self.rows.iter().map(|r| f32::from(r[9])).collect()
    }
}

struct Channels {
    means: [f64; 4],
    stds: [f64; 4],
    levels: [usize; K],
}

impl Channels {
    fn fit(rows: &[Row]) -> Self {
        let (mut means, mut m2) = ([0.; 4], [0.; 4]);
        for (i, row) in rows.iter().enumerate() {
            for j in 0..4 {
                let x = f64::from(row[j + 5]);
                let d = x - means[j];
                means[j] += d / (i + 1) as f64;
                m2[j] += d * (x - means[j]);
            }
        }
        let stds = m2.map(|s| (s / rows.len() as f64).sqrt());
        let mut ids = std::array::from_fn::<_, K, _>(|i| i);
        ids.sort_by_cached_key(|i| i.to_string());
        let mut levels = [0; K];
        for (j, id) in ids.into_iter().enumerate() {
            levels[id] = j + 2;
        }
        Self {
            means,
            stds,
            levels,
        }
    }

    fn profile(&self) -> Value {
        let levels: BTreeMap<_, _> = self
            .levels
            .iter()
            .enumerate()
            .map(|(id, &slot)| (id.to_string(), slot))
            .collect();
        let vocabulary = json!({"width":K + 2, "levels":levels});
        let columns: Vec<_> = (0..4)
            .map(|i| json!({"mean":self.means[i], "std":self.stds[i]}))
            .collect();
        json!({
            "schema":{"task":"multiclass","classes":K,"target":"next",
                "categorical":["lag5","lag4","lag3","lag2","lag1"],
                "features":["distinct","switches","streak","last_count"]},
            "columns":columns, "vocabularies":vec![vocabulary;5],
            "target":{"mean":0.0,"std":1.0}, "model":{"width":32,"blocks":1}
        })
    }

    // All the history fields are present. Channels 4..8 stay zero.
    fn hashes(&self, split: &Split) -> Value {
        let (mut x, mut y) = (Sha256::new(), Sha256::new());
        for row in &split.rows {
            let mut bytes = [0; WIDTH * 4];
            for j in 0..4 {
                let z = ((f64::from(row[5 + j]) - self.means[j]) / self.stds[j]) as f32;
                bytes[j * 4..j * 4 + 4].copy_from_slice(&z.to_le_bytes());
            }
            for (j, &id) in row[..5].iter().enumerate() {
                let offset = 4 * (8 + j * (K + 2) + self.levels[usize::from(id)]);
                bytes[offset..offset + 4].copy_from_slice(&1f32.to_le_bytes());
            }
            x.update(bytes);
            y.update(f32::from(row[9]).to_le_bytes());
        }
        json!({"rows":split.rows.len(), "sha256":sha(split.csv.as_bytes()),
            "matrix_sha256":hex::encode(x.finalize()),"labels_sha256":hex::encode(y.finalize())})
    }
}

/// Reconstruct the mixed visitor inputs without generating training weights.
pub(in crate::compare::paired) fn validation_matrix() -> Result<String> {
    let channels = Channels::fit(&Split::read("train.csv", TRAIN, N)?.rows);
    let split = Split::read("validation.csv", VALID, 37_053)?;
    Ok(serde_json::from_value(
        channels.hashes(&split)["matrix_sha256"].take(),
    )?)
}

pub(super) struct Design {
    recipe: String,
    pub info: Value,
    pub splits: BTreeMap<&'static str, Split>,
    pub weights: BTreeMap<&'static str, Vec<u8>>,
    channels: Channels,
}

impl Design {
    pub fn new() -> Result<Self> {
        let recipe = read("next.yaml", RECIPE)?;
        let names = read("sections.csv", NAMES)?;
        let names: Vec<_> = names.lines().skip(1).map(|s| s.split(',').nth(1)).collect();
        let mut train = Split::read("train.csv", TRAIN, N)?;
        let validation = Split::read("validation.csv", VALID, 37_053)?;
        let channels = Channels::fit(&train.rows);
        let mut counts = [0; K];
        for row in &train.rows {
            counts[usize::from(row[4])] += 1;
        }
        ensure!(counts == COUNTS, "unexpected training counts");
        let weights = counts.map(|n| N as f64 / (K * n) as f64);
        let mut csv = format!("{HEADER},unit,section_weight\n");
        let mut bytes = Vec::with_capacity(4 * N);
        let (mut sum, mut squares) = (0., 0.);
        for (line, row) in train.csv.lines().skip(1).zip(&train.rows) {
            let w = weights[usize::from(row[4])];
            writeln!(csv, "{line},1,{w}")?;
            bytes.extend((w as f32).to_le_bytes());
            let value = f64::from(w as f32);
            sum += value;
            squares += value * value;
        }
        train.csv = csv;
        let unit = 1f32.to_le_bytes().repeat(N);
        let info = json!({
            "source_train_sha256":TRAIN, "recipe_sha256":RECIPE, "sections":names,
            "profile":channels.profile(), "features":WIDTH, "counts":counts,
            "weights":weights, "effective_rows":sum*sum/squares,
            "weights_sha256":{"unit":sha(&unit), "section_weight":sha(&bytes)},
            "splits":{"train":channels.hashes(&train),"validation":channels.hashes(&validation)}
        });
        Ok(Self {
            recipe,
            info,
            channels,
            splits: BTreeMap::from([("train", train), ("validation", validation)]),
            weights: BTreeMap::from([("unit", unit), ("section_weight", bytes)]),
        })
    }

    pub fn add_test(&mut self) -> Result<()> {
        let test = Split::read("test.csv", TEST, 37_276)?;
        self.info["splits"]["test"] = self.channels.hashes(&test);
        self.splits.insert("test", test);
        Ok(())
    }

    pub fn check_files(&self, dir: &Path, trees: bool) -> Result<()> {
        for split in self.splits.keys() {
            let path = dir.join(format!("{split}.csv"));
            let expected = &self.info["splits"][split];
            ensure!(digest(&path)? == expected["sha256"], "changed {split} CSV");
            if trees {
                ensure!(
                    digest(&matrix_path(dir, split))? == expected["matrix_sha256"]
                        && digest(&path.with_extension("labels"))? == expected["labels_sha256"],
                    "changed {split} design matrix or labels"
                );
            }
        }
        for name in self.weights.keys() {
            ensure!(
                digest(&dir.join(format!("{name}.f32")))? == self.info["weights_sha256"][*name],
                "changed {name} weights"
            );
        }
        Ok(())
    }

    pub fn yaml(&self, seed: u64, policy: Policy) -> Result<String> {
        let mut yaml = super::super::seeded_text(&self.recipe, seed)?;
        if let Some(column) = policy.column() {
            yaml = yaml.replace(
                "training: {",
                &format!("training: {{weight_column: {column}, "),
            );
        }
        Ok(yaml)
    }
}
