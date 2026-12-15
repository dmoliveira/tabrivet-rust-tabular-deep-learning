//! Sorted, in-memory reference for the frozen UCI designs. Only train is fitted.
use super::{super::matrix_path, Dataset, Encoding};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
};

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Design {
    pub inputs: usize,
    pub parameters: usize,
    pub piecewise_spill_bytes: Option<u64>,
    pub profile: Value,
    pub buffers: Value,
    pub splits: BTreeMap<String, Value>,
}

// examples/{dataset}/{train,validation,test}.csv at 3d7c29f.
fn sources(dataset: Dataset) -> [(usize, &'static str); 3] {
    match dataset {
        Dataset::Airfoil => [
            (
                887,
                "8f45adf2851532c0d60f71a443b0c5dafc59c64cf2ece46f601056afafeea815",
            ),
            (
                307,
                "62d4c3fac493c13b49cd1b61e8f95978114ae0fc86fd7aa7186717039d4fcfff",
            ),
            (
                309,
                "7e8fe955f5aa76a97e59f99cfd64bc640a3f9fe7e632e43be74a32ddfb5bdd74",
            ),
        ],
        Dataset::Abalone => [
            (
                2440,
                "af037f0064ef1caa3c3a7cd2e3170de460efe27db0b7ec4a0b0e996fdb7cfd9b",
            ),
            (
                453,
                "5cac2d78d33e5d0658ff9f576ffe6e352445d18f88aa453dd7936d09d89df39f",
            ),
            (
                664,
                "fa5994fad1037b69217cf7ca37f574b4f6465ac99fb6876b4f92c1571f033c6c",
            ),
        ],
        Dataset::Bank => [
            (
                24712,
                "0fa29d9a31a30129d0b0a363453374b278c3463dd8ca89a99c205aaa2c15447a",
            ),
            (
                8238,
                "5ad823eb586f86514ba5ff7c90b3a25590d3d239ad3558a806d94d9ee977e8be",
            ),
            (
                8238,
                "773b182abcf20b7d600d465a48b2ec149b9f00ae8a1ec97789f8216585a8c5bf",
            ),
        ],
    }
}

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

struct Split {
    source_sha256: String,
    csv: Vec<u8>,
    numbers: Vec<Vec<f32>>,
    categories: Vec<Vec<String>>,
    labels: Vec<f32>,
}

impl Split {
    fn read(
        dataset: Dataset,
        features: &[String],
        name: &str,
        (n, hash): (usize, &str),
    ) -> Result<Self> {
        let path = format!("examples/{}/{name}.csv", dataset.key());
        let bytes = fs::read(&path)?;
        let source_sha256 = sha(&bytes);
        ensure!(source_sha256 == hash, "changed source: {path}");
        let mut reader = csv::Reader::from_reader(bytes.as_slice());
        let header = reader.headers()?;
        let index = |key: &str| {
            header
                .iter()
                .position(|s| s == key)
                .with_context(|| format!("missing {key}"))
        };
        let numeric = dataset
            .features()
            .iter()
            .map(|s| index(s))
            .collect::<Result<Vec<_>>>()?;
        let categorical = dataset
            .categories()
            .iter()
            .map(|s| index(s))
            .collect::<Result<Vec<_>>>()?;
        let target = index(dataset.target())?;
        // Keep every original CSV field and its order. Only the pad controls
        // need new files; the model schema, not the header, orders inputs.
        let pads = &features[numeric.len()..];
        let mut padded = csv::Writer::from_writer(Vec::new());
        if !pads.is_empty() {
            padded.write_record(header.iter().chain(pads.iter().map(String::as_str)))?;
        }
        let mut numbers: Vec<_> = features.iter().map(|_| Vec::with_capacity(n)).collect();
        let mut categories: Vec<_> = categorical.iter().map(|_| Vec::with_capacity(n)).collect();
        let mut labels = Vec::with_capacity(n);
        for record in reader.records() {
            let row = record?;
            // Keep the original decimal spellings, including Airfoil dB readings.
            for (j, column) in numbers.iter_mut().enumerate() {
                let raw = numeric.get(j).map_or("0", |&k| &row[k]);
                let x = raw.parse::<f32>()?;
                ensure!(x.is_finite(), "unobserved {} in {path}", features[j]);
                column.push(x);
            }
            for (column, &k) in categories.iter_mut().zip(&categorical) {
                let raw = &row[k];
                ensure!(
                    raw == raw.trim()
                        && !raw.is_empty()
                        && !raw.eq_ignore_ascii_case("NA")
                        && !raw.eq_ignore_ascii_case("null")
                );
                column.push(raw.to_owned());
            }
            let y = row[target].parse::<f32>()?;
            ensure!(y.is_finite() && (dataset.classes() == 0 || y == 0. || y == 1.));
            labels.push(y);
            if !pads.is_empty() {
                padded.write_record(row.iter().chain(pads.iter().map(|_| "0")))?;
            }
        }
        ensure!(labels.len() == n, "wrong row count: {path}");
        Ok(Self {
            source_sha256,
            csv: if pads.is_empty() {
                bytes
            } else {
                padded.into_inner()?
            },
            numbers,
            categories,
            labels,
        })
    }
}

#[derive(Serialize)]
struct Scale {
    mean: f64,
    std: f64,
}

fn scale(values: &[f32]) -> Scale {
    let (mut mean, mut squares) = (0., 0.);
    for (i, &value) in values.iter().enumerate() {
        let x = f64::from(value);
        let delta = x - mean;
        mean += delta / (i + 1) as f64;
        squares += delta * (x - mean);
    }
    let std = (squares / values.len() as f64).sqrt();
    Scale {
        mean,
        std: if std == 0. { 1. } else { std },
    }
}

pub(super) fn quantiles(mut sorted: Vec<f32>, bins: usize) -> Result<Vec<f64>> {
    sorted.sort_unstable_by(f32::total_cmp);
    let mut edges = Vec::with_capacity(bins + 1);
    for j in 0..=bins {
        let rank = (sorted.len() - 1) * j;
        let a = f64::from(sorted[rank / bins]);
        let b = f64::from(sorted[rank.div_ceil(bins)]);
        let t = (rank % bins) as f64 / bins as f64;
        edges.push(if a == b { a } else { (1. - t) * a + t * b });
    }
    ensure!(
        edges.windows(2).all(|w| w[0] < w[1]),
        "collapsed {bins}-bin design"
    );
    Ok(edges)
}

#[derive(Serialize)]
struct Vocabulary {
    levels: BTreeMap<String, usize>,
    width: usize,
}

struct Fit {
    columns: Vec<Scale>,
    edges: Vec<f64>,
    vocabularies: Vec<Vocabulary>,
    inputs: usize,
}

impl Fit {
    fn new(dataset: Dataset, encoding: Encoding, train: &Split) -> Result<Self> {
        let columns: Vec<_> = train.numbers.iter().map(|v| scale(v)).collect();
        let edges = match encoding.bins() {
            Some(bins) => quantiles(train.numbers[dataset.features().len() - 1].clone(), bins)?,
            None => Vec::new(),
        };
        let mut inputs = 2 * columns.len() + edges.len().saturating_sub(2);
        let mut vocabularies = Vec::new();
        for column in &train.categories {
            // Slots zero and one are reserved for missing and pooled levels.
            let keys: BTreeSet<_> = column.iter().collect();
            let width = keys.len() + 2;
            let levels = keys.into_iter().cloned().zip(2..width).collect();
            inputs += width;
            vocabularies.push(Vocabulary { levels, width });
        }
        ensure!(
            inputs == dataset.width(encoding),
            "wrong width for {dataset:?} {encoding:?}"
        );
        Ok(Self {
            columns,
            edges,
            vocabularies,
            inputs,
        })
    }

    fn profile(&self, dataset: Dataset, features: &[String], train: &Split) -> Value {
        let (task, target) = if dataset.classes() == 0 {
            ("regression", scale(&train.labels))
        } else {
            ("binary", Scale { mean: 0., std: 1. })
        };
        let mut profile = json!({
            "model":{"width":32,"blocks":dataset.blocks()},
            "schema":{"task":task,"target":dataset.target(),"features":features,"classes":null},
            "columns":self.columns, "target":target
        });
        if !self.edges.is_empty() {
            let feature = features.len() - 1;
            profile["schema"]["piecewise_bins"] =
                json!({(features[feature].as_str()):self.edges.len()-1});
            profile["piecewise_edges"] = json!([{"feature":feature,"edges":self.edges}]);
        }
        if !self.vocabularies.is_empty() {
            profile["schema"]["categorical"] = json!(dataset.categories());
            profile["vocabularies"] = json!(self.vocabularies);
        }
        profile
    }

    fn buffers(&self, dataset: Dataset) -> Value {
        // Packed raw numbers, u16 category slots, label and row permutation.
        let packed = dataset.batch() * (4 * self.columns.len() + 2 * self.vocabularies.len() + 8);
        json!({"shuffle_rows":dataset.batch()*dataset.shuffle(),
            "shuffle_bytes":packed*dataset.shuffle(), "max_shuffle_batches":(64*1024*1024/packed).min(1024),
            "batch_bytes":4*dataset.batch()*(self.inputs+1)})
    }

    fn split(&self, name: &str, split: &Split, output: Option<&Path>) -> Result<Value> {
        let rows = split.labels.len();
        let labels: Vec<_> = split.labels.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut matrix = Vec::with_capacity(4 * rows * self.inputs);
        let mut row = vec![0f32; self.inputs];
        let scalars = self.columns.len() - usize::from(!self.edges.is_empty());
        for i in 0..rows {
            row.fill(0.);
            for (j, scale) in self.columns[..scalars].iter().enumerate() {
                let x = f64::from(split.numbers[j][i]);
                row[j] = ((x - scale.mean) / scale.std) as f32;
            }
            let mut offset = scalars;
            for pair in self.edges.windows(2) {
                let x = f64::from(split.numbers[scalars][i]);
                row[offset] = ((x - pair[0]) / (pair[1] - pair[0])).clamp(0., 1.) as f32;
                offset += 1;
            }
            offset += self.columns.len(); // all missing flags are zero
            for (vocab, column) in self.vocabularies.iter().zip(&split.categories) {
                if let Some(&slot) = vocab.levels.get(&column[i]) {
                    row[offset + slot] = 1.;
                }
                offset += vocab.width;
            }
            ensure!(offset == self.inputs && row.iter().all(|x| x.is_finite()));
            matrix.extend(row.iter().flat_map(|x| x.to_le_bytes()));
        }
        if let Some(dir) = output {
            for (path, bytes) in [
                (dir.join(format!("{name}.csv")), &split.csv),
                (matrix_path(dir, name), &matrix),
                (dir.join(format!("{name}.labels")), &labels),
            ] {
                fs::File::create_new(&path)
                    .with_context(|| format!("create {}", path.display()))?
                    .write_all(bytes)?;
            }
        }
        Ok(
            json!({"rows":rows, "source_sha256":split.source_sha256, "csv_sha256":sha(&split.csv),
            "matrix_sha256":sha(&matrix), "labels_sha256":sha(&labels)}),
        )
    }
}

pub(super) fn build(
    dataset: Dataset,
    encoding: Encoding,
    test: bool,
    output: Option<&Path>,
) -> Result<Design> {
    let mut features: Vec<_> = dataset.features().iter().map(|s| s.to_string()).collect();
    features.extend((1..=encoding.pads()).map(|i| format!("pad{i}")));
    let [training, validation, held_out] = sources(dataset);
    let train = Split::read(dataset, &features, "train", training)?;
    let fit = Fit::new(dataset, encoding, &train)?;
    let profile = fit.profile(dataset, &features, &train);
    let buffers = fit.buffers(dataset);
    let mut splits = BTreeMap::new();
    let earlier = output.filter(|_| !test);
    splits.insert("train".into(), fit.split("train", &train, earlier)?);
    let valid = Split::read(dataset, &features, "validation", validation)?;
    splits.insert(
        "validation".into(),
        fit.split("validation", &valid, earlier)?,
    );
    if test {
        let held = Split::read(dataset, &features, "test", held_out)?;
        splits.insert("test".into(), fit.split("test", &held, output)?);
    }
    Ok(Design {
        inputs: fit.inputs,
        parameters: (fit.inputs + 1) * 32 + dataset.blocks() * 33 * 32 + 33,
        piecewise_spill_bytes: encoding.bins().map(|_| 0),
        profile,
        buffers,
        splits,
    })
}
