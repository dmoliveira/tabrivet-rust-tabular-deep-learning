//! Reference predictions and file checks for the shared-input comparison.
use super::{Case, Encoding, Engine, Experiment, Plan, SEEDS, digest};
use crate::{compare::paired::exports, install::sha256};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, path::Path};

// Independent output-major forward passes, then f64 means in seed order.
// Recreate these CSVs again from the pinned member exports on collection.
const MEANS: [&str; 6] = [
    "cb893127889976bbe3f7ddf3ed7cebc38c0ed53f72e7b350b16da041d256c07c",
    "49ba5896c2630ccb4dd65c4f8743e0f7a164552512637c99f45d16e27e647e55",
    "a5e26727cadf561c234d5797897796f07ec04d00a2c4bb5d1e3f416777e7fa58",
    "426ce341dc7d25a5e25a8ab958d48725690d057ec4d1b04e334ceb8127b1f720",
    "a8afc01b13604240cc416ecb449ca6c0067de8229388e65f5eff60e4113219a9",
    "341140ae8a2f49b9da29a286e6c0fab9229543aa04395242cc4c309fe54d0094",
];

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Trio {
    raw_sha256: String,
    content_sha256: [String; 3],
    exports: [String; 3],
    mean_sha256: String,
}

impl Trio {
    pub fn new(ex: &Experiment, encoding: Encoding, index: usize) -> Result<Self> {
        let fits = ex.paired(Engine::TabRivet, encoding)?;
        let [a, b, c] = fits.map(|f| f.content_sha256.clone().context("missing content ID"));
        Ok(Self {
            raw_sha256: serde_json::from_value(
                ex.designs[&encoding].splits["validation"]["csv_sha256"].clone(),
            )?,
            content_sha256: [a?, b?, c?],
            exports: fits.map(|f| f.exports["validation"].csv_sha256.clone()),
            mean_sha256: MEANS[index].to_owned(),
        })
    }

    pub fn files(&self, root: &Path, case: Case, rows: usize) -> Result<String> {
        ensure!(
            digest(&case.inputs(root).join("validation.csv"))? == self.raw_sha256,
            "changed raw validation inputs"
        );
        let classes = case.dataset.classes();
        let mut models = Vec::new();
        let [a, b, c] = std::array::from_fn(|i| -> Result<_> {
            let member = Case {
                seed: SEEDS[i],
                ..case
            };
            models.push(digest(&member.model(root))?);
            let path = member.folder(root).join("validation.csv");
            ensure!(
                digest(&path)? == self.exports[i],
                "different export for {member:?}"
            );
            exports::predictions(&fs::read(path)?, rows, classes)
        });
        let mean = exports::mean_predictions(classes, &[a?, b?, c?]);
        let mut csv = csv::Writer::from_writer(Vec::new());
        if classes == 0 {
            csv.write_record(["prediction"])?;
            for p in mean {
                csv.serialize((p,))?;
            }
        } else {
            ensure!(classes == 2);
            csv.write_record(["prediction", "probability_0", "probability_1"])?;
            for &[label, p0, p1] in mean.as_chunks::<3>().0 {
                csv.serialize((label as usize, p0, p1))?;
            }
        }
        ensure!(
            sha256(csv.into_inner()?.as_slice())? == self.mean_sha256,
            "different reconstructed mean"
        );
        // Metadata ordering can change the file hashes. Preserve the ordered
        // fingerprint for this run; every worker also verifies the content IDs.
        sha256(serde_json::to_vec(&models)?.as_slice())
    }

    pub fn output(&self, rows: usize, batch: usize, format: &str) -> Value {
        let solo = format == "solo";
        json!({"format":format, "batch":batch, "rows":rows,
            "members":&self.content_sha256[..if solo { 1 } else { 3 }],
            "csv_sha256":if solo { &self.exports[0] } else { &self.mean_sha256 }})
    }
}
