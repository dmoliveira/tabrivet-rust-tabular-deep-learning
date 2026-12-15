//! Reconstruct the v1 content identity, exact file size and probe scores
//! without linking the library or allocating the generated weight vector.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fmt::Write,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq)]
pub(super) struct Fixture {
    terms: usize,
    hidden: usize,
}

pub(super) const CASES: [Fixture; 4] = [
    Fixture {
        terms: 84,
        hidden: 0,
    },
    Fixture {
        terms: 23_104,
        hidden: 0,
    },
    Fixture {
        terms: 23_104,
        hidden: 64,
    },
    Fixture {
        terms: 100_000,
        hidden: 256,
    },
];

impl Fixture {
    pub(super) fn label(self) -> String {
        let model = if self.hidden == 0 {
            "Logistic".into()
        } else {
            format!("ReLU {}", self.hidden)
        };
        format!(
            "{} terms · {model}",
            super::super::charts::grouped(self.terms as u64)
        )
    }

    pub(super) fn path(self, dir: &Path) -> PathBuf {
        dir.join(format!("{}-{}.safetensors", self.terms, self.hidden))
    }

    pub(super) fn command(self, worker: &Path, model: &Path) -> Command {
        let mut cmd = Command::new(worker);
        cmd.arg(model)
            .arg(self.terms.to_string())
            .arg(self.hidden.to_string());
        cmd
    }

    pub(super) fn inspection(self, local: Option<&Path>, file_hash: &str) -> Result<Value> {
        let Self { terms, hidden } = self;
        let (architecture, width, tail) = if hidden == 0 {
            (json!({"kind":"logistic"}), 4, 0)
        } else {
            (
                json!({"kind":"relu", "hidden":hidden}),
                hidden,
                4 * (hidden + 1),
            )
        };
        let n = (terms + 1) * width + tail;
        let mut header =
            format!(r#"{{"version":1,"inputs":{terms},"hidden":{hidden},"classes":4,"features":["#);
        for i in 0..terms {
            if i > 0 {
                header.push(',');
            }
            write!(header, "\"t{i:05}\"")?;
        }
        header.push_str(r#"],"labels":["a","b","c","d"]}"#);
        let mut hash = Sha256::new();
        hash.update(b"tabrivet-sparse-classifier-v1\0");
        hash.update((header.len() as u64).to_le_bytes());
        hash.update(header.as_bytes());
        hash.update((4 * n as u64).to_le_bytes());
        let period: Vec<_> = (-128..=128)
            .flat_map(|v| (v as f32 / 1024.).to_le_bytes())
            .collect();
        for _ in 0..n / 257 {
            hash.update(&period);
        }
        hash.update(&period[..4 * (n % 257)]);
        let id = hex::encode(hash.finalize());
        let outer = json!({
            "__metadata__":{"tabrivet_sparse_classifier":header, "sha256":id},
            "parameters":{"dtype":"F32", "shape":[n], "data_offsets":[0,4*n]},
        });
        let len = serde_json::to_vec(&outer)?.len().next_multiple_of(8);
        let size = 8 + len + 4 * n;
        if let Some(dir) = local {
            // A local manifest can change along with a file. Compare against
            // the generated mapping and weights as well as the recorded hash.
            let mut file = File::open(self.path(dir))?;
            let mut prefix = [0; 8];
            file.read_exact(&mut prefix)?;
            ensure!(
                file.metadata()?.len() == size as u64 && u64::from_le_bytes(prefix) == len as u64,
                "changed baseline file size or header length"
            );
            let mut metadata = vec![0; len];
            file.read_exact(&mut metadata)?;
            ensure!(
                serde_json::from_slice::<Value>(&metadata)? == outer,
                "changed baseline metadata"
            );
            let mut hash = Sha256::new().chain_update(prefix).chain_update(metadata);
            let block = period.repeat(64);
            let mut buffer = vec![0; block.len()];
            for start in (0..4 * n).step_by(block.len()) {
                let chunk = &mut buffer[..(4 * n - start).min(block.len())];
                file.read_exact(chunk)?;
                ensure!(chunk == &block[..chunk.len()], "changed baseline weights");
                hash.update(chunk);
            }
            ensure!(
                file.read(&mut [0])? == 0 && hex::encode(hash.finalize()) == file_hash,
                "changed baseline file"
            );
        }
        Ok(json!({
            "version":1, "labels":["a","b","c","d"], "content_sha256":id, "artifact_bytes":size,
            "architecture":architecture, "embedding_width":width, "parameters":n, "parameter_bytes":4*n,
            "features":"words", "terms":terms, "words":terms, "trigrams":0, "term_bytes":6*terms,
        }))
    }

    pub(super) fn check_probe(self, probe: &Value) -> Result<()> {
        let actual: [f64; 4] = serde_json::from_value(probe.clone())?;
        let w = |i: usize| ((i % 257) as f64 - 128.) / 1024.;
        let active =
            |d: usize, j: usize| w(j) + w((self.terms - 1) * d + j) + w(self.terms * d + j);
        let h = self.hidden;
        let head = (self.terms + 1) * h;
        let scores = [0, 1, 2, 3].map(|k| {
            if h == 0 {
                active(4, k)
            } else {
                w(head + 4 * h + k)
                    + (0..h)
                        .map(|j| active(h, j).max(0.) * w(head + 4 * j + k))
                        .sum::<f64>()
            }
            .exp()
        });
        let total = scores.iter().sum::<f64>();
        ensure!(
            actual
                .iter()
                .zip(scores)
                .all(|(&p, s)| p == f64::from((s / total) as f32)),
            "incorrect first and last word prediction"
        );
        Ok(())
    }
}
