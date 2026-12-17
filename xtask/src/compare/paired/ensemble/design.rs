//! Reconstruct every transform from the original training file, independently
//! of the TabRivet executable used to supply XGBoost's features.
use super::{
    super::{Scale, scale},
    Dataset, digest, inputs, sha256,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Design {
    pub recipe_sha256: String,
    pub profile: Value,
    pub splits: BTreeMap<String, Matrix>,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Matrix {
    pub rows: usize,
    pub csv_sha256: String,
    pub matrix_sha256: String,
    pub labels_sha256: String,
}

impl Dataset {
    pub(super) fn recipe(self) -> PathBuf {
        self.source().join(if self == Self::Airfoil {
            "regression.yaml"
        } else {
            "classifier.yaml"
        })
    }

    // Frozen recipe, train, validation and test in that order.
    pub(super) fn pinned(self) -> [&'static str; 4] {
        match self {
            Self::Airfoil => [
                "644c56dfb0907880e0a4d7e9c85d5f7c301dc3b38577afc011eb7270299378cb",
                "8f45adf2851532c0d60f71a443b0c5dafc59c64cf2ece46f601056afafeea815",
                "62d4c3fac493c13b49cd1b61e8f95978114ae0fc86fd7aa7186717039d4fcfff",
                "7e8fe955f5aa76a97e59f99cfd64bc640a3f9fe7e632e43be74a32ddfb5bdd74",
            ],
            Self::Spam => [
                "bd93e0c0f4cec99d8854c29bb56e000fe9820669ff9bad1bbd4f23a716e5d34a",
                "da11857a9cf4f6a89df4ab24a34cea4338cabf637566428438e06a6701c8e391",
                "61c1d48afa43f41ec87b09bbace4c573be8b7dde59efbbe174c99e6bd57f9d8c",
                "a444002a1e8b7e33aa1927292c6ee26f733a2fa4b89fac2ba2314302a68ee69a",
            ],
            Self::Digits => [
                "975dd85b5958d8ad7b0c97fc23dacad0cbd00a24bb438096b218d0ebb7b598c7",
                "2b0a5e862ea25ad9fa071e2b1e73517ab92769a974d8f510d9b608b5c3c7593f",
                "9abffb4f7141ede8ce3b15653fcd424f59025f773d9db3d20b799d56bfde709e",
                "2af572f8217fab1f181e0a0fdfe25d5bed2507605513881b2585c1bd5ca4eb80",
            ],
        }
    }
}

pub(super) fn build(d: Dataset, test: bool) -> Result<Design> {
    let [recipe, train, validation, held] = d.pinned();
    let recipe_sha256 = digest(&d.recipe())?;
    ensure!(recipe_sha256 == recipe, "changed {d:?} recipe");
    let (ids, labels) = inputs(&d.source(), test, d.target())?;
    let (task, width, blocks) = match d {
        Dataset::Airfoil => ("regression", 32, 2),
        Dataset::Spam => ("binary", 48, 1),
        Dataset::Digits => ("multiclass", 96, 2),
    };
    let classes = (d.classes() > 2).then_some(d.classes());
    let target = if d == Dataset::Airfoil {
        scale(&labels["train"].values)
    } else {
        Scale { mean: 0., std: 1. }
    };
    let mut features = Vec::new();
    let mut columns = Vec::new();
    let mut splits = BTreeMap::new();
    for (name, hash) in [("train", train), ("validation", validation), ("test", held)]
        .into_iter()
        .take(2 + usize::from(test))
    {
        ensure!(ids[name]["sha256"] == hash, "changed {d:?} {name}");
        let y = &labels[name].values;
        let mut csv = csv::Reader::from_path(d.source().join(format!("{name}.csv")))?;
        let header = csv.headers()?;
        if name == "train" {
            features = if d == Dataset::Airfoil {
                [
                    "ln_frequency",
                    "angle_deg",
                    "ln_chord",
                    "ln_speed",
                    "ln_relative",
                ]
                .map(str::to_owned)
                .to_vec()
            } else {
                header
                    .iter()
                    .filter(|&k| k != d.target())
                    .map(str::to_owned)
                    .collect()
            };
            ensure!(features.len() * 2 == d.channels());
        }
        let indices = features
            .iter()
            .map(|k| header.iter().position(|h| h == k).context("feature"))
            .collect::<Result<Vec<_>>>()?;
        let mut x = vec![Vec::with_capacity(y.len()); features.len()];
        for row in csv.records() {
            let row = row?;
            for (values, &index) in x.iter_mut().zip(&indices) {
                let value = row[index].parse::<f32>()?;
                ensure!(value.is_finite());
                values.push(value);
            }
        }
        if name == "train" {
            columns = x.iter().map(|values| scale(values)).collect();
        }
        let mut matrix = Vec::with_capacity(y.len() * d.channels() * 4);
        for i in 0..y.len() {
            for (raw, s) in x.iter().zip(&columns) {
                let value = ((f64::from(raw[i]) - s.mean) / s.std) as f32;
                matrix.extend_from_slice(&value.to_le_bytes());
            }
            // All measurements are present, including meaningful zeros.
            matrix.resize(matrix.len() + 4 * features.len(), 0);
        }
        let targets: Vec<_> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
        splits.insert(
            name.into(),
            Matrix {
                rows: y.len(),
                csv_sha256: hash.into(),
                matrix_sha256: sha256(matrix.as_slice())?,
                labels_sha256: sha256(targets.as_slice())?,
            },
        );
    }
    let profile = json!({"schema":{"task":task,"target":d.target(),"features":features,"classes":classes},
        "model":{"width":width,"blocks":blocks},"columns":columns,"target":target});
    Ok(Design {
        recipe_sha256,
        profile,
        splits,
    })
}
