//! Split only validation. A held-out file is never opened by this constructor.
use super::{Dataset, design, digest, sha256};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::Path};

pub(super) struct Data {
    pub dataset: Dataset,
    pub inputs: Value,
    pub profile: Value,
    pub selected: Vec<usize>,
    pub labels: Vec<usize>,
    pub calibration_sha256: String,
    selection: String,
    calibration: String,
}

fn bytes(d: Dataset, line: &str) -> Result<Vec<u8>> {
    let (x, _) = line.rsplit_once(',').context("missing class")?;
    let mut data = Vec::new();
    for s in x.split(',') {
        if d == Dataset::Spam {
            let v: f32 = s.parse()?;
            data.extend_from_slice(&if v == 0. { 0_f32 } else { v }.to_le_bytes());
        } else {
            data.push(s.parse()?);
        }
    }
    ensure!(data.len() == if d == Dataset::Spam { 57 * 4 } else { 64 });
    Ok(data)
}

fn labels(d: Dataset, text: &str) -> Result<Vec<usize>> {
    text.lines()
        .skip(1)
        .map(|line| {
            let y = line.rsplit_once(',').context("missing class")?.1.parse()?;
            ensure!(y < d.classes(), "label out of range");
            Ok(y)
        })
        .collect()
}

impl Data {
    pub fn new(d: Dataset) -> Result<Self> {
        let (start, rows, distinct, hashes) = match d {
            Dataset::Spam => (
                60,
                [425, 450],
                [400, 429],
                [
                    "f966d02558af411ddddd60d7dc84a03f45881b9f993096c2a678777fbb5ba888",
                    "0cddce59731829d36e02004a3919662e578b9cbb0dfbaac3d8cabffa91fd2041",
                ],
            ),
            Dataset::Digits => (
                80,
                [364, 405],
                [364, 405],
                [
                    "485fe6841e65f783dfe100c00b6dedf81c80c56e5837f350939e14a09b854553",
                    "18776aa0befbf5f69ee63d58cd6b04e0beb86e96143a29bca2a2b53405a64df6",
                ],
            ),
            Dataset::Airfoil => anyhow::bail!("expected a classifier"),
        };
        let design = design::build(d, false)?;
        let text = fs::read_to_string(d.source().join("validation.csv"))?;
        let mut lines = text.split_inclusive('\n');
        let header = lines.next().context("missing header")?;
        let mut csv = [header.to_owned(), header.to_owned()];
        let mut seen = [BTreeSet::new(), BTreeSet::new()];
        for line in lines {
            let id = Sha256::digest(bytes(d, line)?);
            let bucket = u64::from_be_bytes(id[..8].try_into()?) % 100;
            ensure!(
                (start..start + 20).contains(&bucket),
                "unexpected validation bucket"
            );
            let side = usize::from(bucket >= start + 10);
            csv[side].push_str(line);
            seen[side].insert(id);
        }
        let [selection, calibration] = csv;
        let selected = labels(d, &selection)?;
        let labels = labels(d, &calibration)?;
        ensure!(
            [selected.len(), labels.len()] == rows
                && seen.each_ref().map(BTreeSet::len) == distinct
                && seen[0].is_disjoint(&seen[1])
                && sha256(selection.as_bytes())? == hashes[0]
                && sha256(calibration.as_bytes())? == hashes[1],
            "different selection or calibration split for {d:?}"
        );
        let train = &design.splits["train"];
        let inputs = json!({"train":{"rows":train.rows,"sha256":train.csv_sha256},
            "validation":{"rows":rows[0],"sha256":hashes[0]}});
        Ok(Self {
            dataset: d,
            inputs,
            profile: design.profile,
            selected,
            labels,
            selection,
            calibration,
            calibration_sha256: hashes[1].into(),
        })
    }

    /// Independent of SDK preprocessing. The pinned classifier CSVs list
    /// every numeric feature in schema order followed by the class.
    pub fn selection_matrix(&self) -> Result<String> {
        let columns = self.profile["columns"]
            .as_array()
            .context("training scales")?;
        let mut hash = Sha256::new();
        for line in self.selection.lines().skip(1) {
            let mut cells = line.split(',');
            for scale in columns {
                let x: f32 = cells.next().context("missing feature")?.parse()?;
                let mean = scale["mean"].as_f64().context("mean")?;
                let std = scale["std"].as_f64().context("std")?;
                let z = ((f64::from(x) - mean) / std) as f32;
                hash.update(if z == 0. { 0_f32 } else { z }.to_le_bytes());
            }
            ensure!(cells.count() == 1);
            for _ in columns {
                hash.update(0_f32.to_le_bytes());
            }
        }
        Ok(hex::encode(hash.finalize()))
    }

    pub fn plan(&self) -> Result<Value> {
        let [recipe, _, validation, test] = self.dataset.pinned();
        Ok(
            json!({"dataset":self.dataset,"recipe_sha256":recipe, "validation_source_sha256":validation,
            "profile_sha256": crate::compare::calls::json_digest(&self.profile)?, "inputs":self.inputs,
            "calibration":{"rows":self.labels.len(),"sha256":self.calibration_sha256},
            "test_sha256":test}),
        )
    }

    pub fn write(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        fs::copy(
            self.dataset.source().join("train.csv"),
            dir.join("train.csv"),
        )?;
        fs::write(dir.join("validation.csv"), &self.selection)?;
        fs::write(dir.join("calibration.csv"), &self.calibration)?;
        self.check(dir)
    }

    pub fn check(&self, dir: &Path) -> Result<()> {
        ensure!(
            digest(&dir.join("train.csv"))? == self.inputs["train"]["sha256"]
                && digest(&dir.join("validation.csv"))? == self.inputs["validation"]["sha256"]
                && digest(&dir.join("calibration.csv"))? == self.calibration_sha256,
            "changed local split for {:?}",
            self.dataset
        );
        Ok(())
    }

    pub fn test(&self) -> Result<Vec<usize>> {
        let d = self.dataset;
        let text = fs::read_to_string(d.source().join("test.csv"))?;
        ensure!(
            sha256(text.as_bytes())? == d.pinned()[3],
            "changed {d:?} test split"
        );
        let y = labels(d, &text)?;
        ensure!(y.len() == if d == Dataset::Spam { 855 } else { 1797 });
        Ok(y)
    }
}
