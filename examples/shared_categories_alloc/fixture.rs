//! Bind the validation rows and saved CLI answers before exercising the SDK.
use anyhow::{Context, Result, ensure};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::Path};
use tabrivet::{Backend, ClassScore, Prediction, Predictor, Row, Task};

const ROWS: usize = 30_946;
const VALIDATION: &str = "369d165e4a8e075339684aa051f6e77fb3228d5b49fc4a53e1d534d71f01d73d";

pub fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn read<T: DeserializeOwned>(path: &Path, header: &[&str]) -> Result<(String, Vec<T>)> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    let mut csv = csv::Reader::from_reader(bytes.as_slice());
    ensure!(
        csv.headers()?.iter().eq(header.iter().copied()),
        "bad header: {}",
        path.display()
    );
    let records = csv.deserialize().collect::<csv::Result<Vec<T>>>()?;
    ensure!(records.len() == ROWS, "wrong row count: {}", path.display());
    Ok((digest(&bytes), records))
}

type Buyer = (f32, f32, String, usize);

pub struct Input<'a> {
    numbers: [Option<f32>; 2],
    key: [Option<&'a str>; 1],
}

impl Input<'_> {
    pub fn row(&self) -> Row<'_> {
        Row::new(&self.numbers, &self.key)
    }
}

#[derive(serde::Deserialize)]
pub struct Expected(usize, f64, f64);

impl Expected {
    fn probability(&self, class: usize) -> f64 {
        if class == 0 { self.1 } else { self.2 }
    }

    pub fn full(&self, answer: &Prediction) -> bool {
        matches!(answer, Prediction::Classification { prediction, probabilities }
            if *prediction == self.0 && probabilities.len() == 2
                && probabilities[0].to_bits() == self.1.to_bits()
                && probabilities[1].to_bits() == self.2.to_bits())
    }

    pub fn top(&self, list: &[ClassScore]) -> bool {
        matches!(list, [score] if score.class == self.0
            && score.probability.to_bits() == self.probability(self.0).to_bits())
    }
}

fn quality(buyers: &[Buyer], answers: &[Expected]) -> Result<Value> {
    let mut hits = 0usize;
    let mut loss = 0.;
    for (buyer, answer) in buyers.iter().zip(answers) {
        let Expected(class, p, q) = *answer;
        ensure!(
            (0.0..=1.).contains(&p)
                && (0.0..=1.).contains(&q)
                && (p + q - 1.).abs() < 1e-12
                && class == usize::from(q > p),
            "invalid binary prediction"
        );
        hits += usize::from(class == buyer.3);
        loss -= answer.probability(buyer.3).ln();
    }
    ensure!(loss.is_finite());
    Ok(json!({"hits":hits, "log_loss":loss / buyers.len() as f64}))
}

pub struct Fixture {
    pub model: Predictor,
    pub model_sha256: String,
    pub validation_sha256: String,
    pub csv_sha256: Value,
    pub quality: Value,
    pub mean: Vec<Expected>,
    pub member: Vec<Expected>,
    buyers: Vec<Buyer>,
}

impl Fixture {
    pub fn open(root: &Path, buckets: usize) -> Result<Self> {
        let columns = match buckets {
            128 => 134,
            256 => 262,
            4096 => 4096,
            _ => anyhow::bail!("expected 128, 256 or 4096 buckets"),
        };
        let dir = root.join(buckets.to_string());
        let path = dir.join("best.safetensors");
        let model_sha256 = digest(&fs::read(&path)?);
        let model = Predictor::load(&path, Backend::Cpu)?;
        let p = model.profile();
        ensure!(
            p.schema.task == Task::Binary
                && p.schema.target == "bought"
                && p.schema.features == ["frequency", "recency"]
                && p.schema.categorical == ["key"]
                && p.schema.hash_buckets.get("key") == Some(&buckets)
                && p.model.shared_members == 3
                && p.model.width == 16
                && p.model.blocks == 1
                && p.inputs() == columns
                && p.vocabularies[0].observed_levels() == columns - 6,
            "unexpected shared buyer model"
        );

        let (validation_sha256, buyers) = read::<Buyer>(
            &root.join("validation.csv"),
            &["frequency", "recency", "key", "bought"],
        )?;
        ensure!(
            validation_sha256 == VALIDATION,
            "validation digest mismatch"
        );
        ensure!(buyers.iter().filter(|b| b.3 == 1).count() == 5_739);
        let vocab = &p.vocabularies[0];
        let mut unseen = BTreeSet::new();
        let mut count = 0;
        for (_, _, key, _) in &buyers {
            if vocab.id(Some(key)).is_none() {
                count += 1;
                unseen.insert(vocab.bucket(key).context("invalid key")?);
            }
        }
        ensure!((count, unseen.len()) == if buckets == 4096 { (10, 5) } else { (0, 0) });

        let full = ["prediction", "probability_0", "probability_1"];
        let (mean_hash, mean) = read::<Expected>(&dir.join("mean.csv"), &full)?;
        let (member_hash, member) = read::<Expected>(&dir.join("member.csv"), &full)?;
        let (top_hash, top) = read::<(usize, f64)>(
            &dir.join("top.csv"),
            &["class_rank_1", "probability_rank_1"],
        )?;
        // Once bound to the mean, the same reference checks both SDK routes.
        for (i, ((class, prob), answer)) in top.into_iter().zip(&mean).enumerate() {
            ensure!(
                class == answer.0 && prob.to_bits() == answer.probability(class).to_bits(),
                "top.csv disagrees with mean.csv at row {i}"
            );
        }
        let csv_sha256 = json!({"mean":mean_hash, "top":top_hash, "member":member_hash});
        let quality = json!({"mean":quality(&buyers, &mean)?, "member":quality(&buyers, &member)?});
        let data = Self {
            model,
            model_sha256,
            validation_sha256,
            csv_sha256,
            quality,
            mean,
            member,
            buyers,
        };
        data.check_manifest(root, buckets)?;
        Ok(data)
    }

    fn check_manifest(&self, root: &Path, buckets: usize) -> Result<()> {
        let path = root.join("verified-models.json");
        if path.try_exists()? {
            let manifest: Value = serde_json::from_slice(&fs::read(path)?)?;
            let fit = manifest["fits"]
                .as_array()
                .context("missing fits")?
                .iter()
                .find(|f| f["buckets"] == buckets)
                .context("missing fit")?;
            ensure!(
                manifest["validation_sha256"] == self.validation_sha256
                    && fit["model_sha256"] == self.model_sha256
                    && fit["content_sha256"] == self.model.content_sha256()
                    && fit["csv"] == self.csv_sha256,
                "digest mismatch against verified-models.json"
            );
        }
        Ok(())
    }

    pub fn inputs(&self) -> Vec<Input<'_>> {
        self.buyers
            .iter()
            .map(|b| Input {
                numbers: [Some(b.0), Some(b.1)],
                key: [Some(&b.2)],
            })
            .collect()
    }
}
