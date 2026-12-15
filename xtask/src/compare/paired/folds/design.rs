//! Independently recover the training-only scales and the exact float32
//! matrices from the bundled, complete motion measurements during replay.
use super::partition::Table;
use anyhow::{Result, ensure};
use csv::StringRecord;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

const N: usize = 36;
type Window = [f64; N];

pub(super) struct Design {
    schema: Value,
    source: Vec<Window>,
    validation: Vec<Window>,
}

fn values(rows: &[StringRecord]) -> Result<Vec<Window>> {
    rows.iter()
        .map(|row| {
            let mut x = [0.; N];
            for (value, cell) in x.iter_mut().zip(row.iter().skip(2)) {
                *value = f64::from(cell.parse::<f32>()?);
                ensure!(value.is_finite(), "incomplete phone measurement");
            }
            Ok(x)
        })
        .collect()
}

impl Design {
    pub fn new(table: &Table, validation: &[u8]) -> Result<Self> {
        let mut reader = csv::Reader::from_reader(validation);
        ensure!(
            table.header.len() == N + 2
                && table.header.iter().take(2).eq(["subject", "activity"])
                && reader.headers()? == &table.header
        );
        let validation = reader.into_records().collect::<csv::Result<Vec<_>>>()?;
        let ids = |rows: &[StringRecord]| {
            rows.iter()
                .map(|r| r[0].to_owned())
                .collect::<BTreeSet<_>>()
        };
        let source = ids(&table.rows);
        let people = ids(&validation);
        ensure!(
            validation.len() == 1390
                && source.len() == 17
                && people.len() == 4
                && source.is_disjoint(&people),
            "unexpected or shared early-stopping participants"
        );
        Ok(Self {
            schema: json!({"task":"multiclass","target":"activity","classes":6,
                "features":table.header.iter().skip(2).collect::<Vec<_>>()}),
            source: values(&table.rows)?,
            validation: values(&validation)?,
        })
    }

    pub fn verify(&self, data: &Value, assignment: &[usize], id: usize, trees: bool) -> Result<()> {
        let profile = &data["profile"];
        ensure!(
            profile["schema"] == self.schema
                && data["features"] == 2 * N
                && profile["model"] == json!({"blocks":1,"width":64})
                && data["training"]
                    == json!({
                        "batch_size":128,"checkpoint_steps":1000,"device":"cpu","epochs":80,
                        "learning_rate":0.003,"patience":10,"shuffle_batches":64,"threads":1,
                        "weight_decay":0.01
                    }),
            "unexpected phone inputs or training settings"
        );
        // Compute moments in original CSV order, omitting the outer fold.
        let mut mean = [0.; N];
        let mut variance = [0.; N];
        let mut n = 0.;
        for (x, &fold) in self.source.iter().zip(assignment) {
            if fold != id {
                n += 1.;
                for i in 0..N {
                    let d = x[i] - mean[i];
                    mean[i] += d / n;
                    variance[i] += d * (x[i] - mean[i]);
                }
            }
        }
        let std = variance.map(|m2| if m2 > 0. { (m2 / n).sqrt() } else { 1. });
        let scales = (0..N)
            .map(|i| json!({"mean":mean[i],"std":std[i]}))
            .collect::<Vec<_>>();
        ensure!(
            profile["columns"] == json!(scales),
            "changed fold preprocessing"
        );
        if trees {
            let mut hashes = [Sha256::new(), Sha256::new(), Sha256::new()];
            let source = self
                .source
                .iter()
                .zip(assignment)
                .map(|(x, &fold)| (x, usize::from(fold == id)));
            for (x, split) in source.chain(self.validation.iter().map(|x| (x, 2))) {
                // All missingness channels are zero for these complete inputs.
                let mut bytes = [0u8; N * 8];
                for i in 0..N {
                    let z = ((x[i] - mean[i]) / std[i]) as f32;
                    bytes[i * 4..i * 4 + 4].copy_from_slice(&z.to_le_bytes());
                }
                hashes[split].update(bytes);
            }
            for (split, hash) in ["train", "test", "validation"].into_iter().zip(hashes) {
                ensure!(
                    data["matrices"][split]["sha256"] == hex::encode(hash.finalize()),
                    "changed {split} matrix"
                );
            }
        }
        Ok(())
    }
}
