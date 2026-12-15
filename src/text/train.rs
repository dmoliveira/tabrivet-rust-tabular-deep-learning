//! Fit a training-only vocabulary, then encode both splits against it.
use super::rows;
use crate::config::{Data, FORMAT, read_settings};
use crate::data::Dataset;
use crate::features::{BinaryVocabulary, TextFeatures, VocabularyLimits};
use crate::matrix::classifier::{self, Architecture, Shape};
use crate::matrix::{CsrMatrix, MatrixSummary};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

const MAX_ROWS: usize = 1 << 21;
const MAX_CSR_BYTES: usize = 128 << 20;
const MAX_FIT_BYTES: usize = 256 << 20;

/// Versioned sparse text recipe. Relative CSV paths resolve beside the recipe.
/// Each split allows 2²¹ rows (at most 16 MiB of class IDs on 64-bit targets)
/// and 128 MiB of logical CSR buffers. Fitting has a separate 256 MiB budget.
/// These limits exclude allocator overhead, spare capacity and other process memory.
/// Uses default [`VocabularyLimits`] and conservatively budgets the ordered
/// term and label names against the classifier's 2 MiB header limit.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Recipe format, currently 1.
    pub version: u32,
    /// Distinct training and validation CSVs.
    pub data: Data,
    /// Document column name.
    pub text: String,
    /// Exact class label column name.
    pub target: String,
    /// Two to 256 unique labels in probability order. All must occur in training.
    /// Labels and column names must be trimmed, control-free and 1..=256 UTF-8 bytes.
    pub labels: Vec<String>,
    /// Binary text units, default words.
    #[serde(default)]
    pub features: TextFeatures,
    /// Minimum training documents per term, 1..=2²¹ (default 1).
    #[serde(default = "one")]
    pub min_df: usize,
    /// Zero for logistic regression (default), otherwise 1..=1024 ReLU units.
    #[serde(default)]
    pub hidden: usize,
    /// Full training passes, 1..=1000 (default 8).
    #[serde(default = "epochs")]
    pub epochs: usize,
    /// AdaGrad rate in (0, 1]. Defaults to 0.10 for logistic and 0.03 for ReLU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learning_rate: Option<f32>,
    /// ReLU initialization fan-in, 1..=100000 (default 9).
    #[serde(default = "active_inputs")]
    pub active_inputs: usize,
    /// Initialization and shuffle seed, default 42.
    #[serde(default = "seed")]
    pub seed: u64,
}

fn one() -> usize {
    1
}
fn epochs() -> usize {
    8
}
fn active_inputs() -> usize {
    9
}
fn seed() -> u64 {
    42
}

/// One encoded CSV, including rows with no retained terms.
#[derive(Debug, Serialize)]
pub struct Split {
    /// Data records, excluding the header.
    pub rows: u64,
    /// SHA-256 of the complete CSV bytes.
    pub sha256: String,
    /// Counts in [`Report::labels`] order.
    pub class_counts: Vec<usize>,
    /// Logical matrix sizes and density.
    pub csr: MatrixSummary,
    /// Bias-only rows after vocabulary lookup.
    pub empty_rows: usize,
}

/// Mean cross-entropy losses in nats.
#[derive(Debug, Serialize)]
pub struct Epoch {
    /// One-based pass number.
    pub epoch: usize,
    /// Training loss measured before each row update.
    pub online_loss: f64,
    /// Fixed end-of-pass model evaluated on validation.
    pub validation_loss: f64,
}

/// Data and model preflight shared by [`Config::check`] and [`Config::train`].
#[derive(Debug, Serialize)]
pub struct Report {
    /// Class names in probability order.
    pub labels: Vec<String>,
    /// Requested extraction mode before frequency filtering.
    pub features: TextFeatures,
    /// Training document frequency threshold.
    pub min_df: usize,
    /// Retained vocabulary width.
    pub terms: usize,
    /// Retained whole words.
    pub words: usize,
    /// Retained character triples.
    pub trigrams: usize,
    /// UTF-8 bytes in retained term names, including triple markers.
    pub term_bytes: usize,
    /// Auxiliary lookup bytes during encoding, separate from CSR and fit buffers.
    pub lookup_bytes: usize,
    /// Verified second training pass.
    pub train: Split,
    /// Validation encoded with the frozen training vocabulary.
    pub validation: Split,
    /// Trainable weights and biases.
    pub parameters: usize,
    /// Logical classifier fit buffers, excluding input matrices and targets.
    pub fit_bytes: usize,
    /// Earliest minimum validation loss, one-based; absent for checks.
    pub best_epoch: Option<usize>,
    /// All completed passes, empty for checks.
    pub history: Vec<Epoch>,
    /// Saved classifier content digest, absent for checks.
    pub content_sha256: Option<String>,
}

struct Encoded {
    x: CsrMatrix,
    y: Vec<usize>,
    split: Split,
}

impl Config {
    /// Load YAML or TOML, validate settings and resolve both input files.
    pub fn load(path: &Path) -> Result<Self> {
        let path = path
            .canonicalize()
            .with_context(|| format!("cannot open config {}", path.display()))?;
        let mut config: Self = read_settings(&path)?;
        config.classifier()?;
        let base = path.parent().context("expected a config file")?;
        for input in [&mut config.data.train, &mut config.data.validation] {
            *input = base
                .join(&*input)
                .canonicalize()
                .with_context(|| format!("cannot locate {}", input.display()))?;
            ensure!(
                input.is_file(),
                "{} must be a regular file",
                input.display()
            );
        }
        ensure!(
            config.data.train != config.data.validation,
            "training and validation require different files"
        );
        Ok(config)
    }

    /// Encode both CSVs and check fit budgets without optimizing or writing a file.
    /// Distinct file hashes do not rule out overlapping documents.
    pub fn check(&self) -> Result<Report> {
        self.run(None)
    }

    /// Fit and atomically publish the best classifier to a new SafeTensors file.
    pub fn train(&self, output: &Path) -> Result<Report> {
        ensure!(
            !output.try_exists()?,
            "{} exists, choose a new output",
            output.display()
        );
        self.run(Some(output))
    }

    fn classifier(&self) -> Result<classifier::Config> {
        ensure!(
            self.version == FORMAT,
            "unsupported config version {}, expected {FORMAT}",
            self.version
        );
        ensure!(
            self.text != self.target,
            "text and target must be different columns"
        );
        ensure!(
            (2..=256).contains(&self.labels.len()),
            "expected 2 to 256 labels"
        );
        for name in [&self.text, &self.target].into_iter().chain(&self.labels) {
            ensure!(
                (1..=256).contains(&name.len())
                    && name.trim() == name
                    && !name.contains(char::is_control),
                "column names and labels must be trimmed, nonempty, control-free and at most 256 bytes"
            );
        }
        let mut seen = HashSet::new();
        ensure!(
            self.labels.iter().all(|name| seen.insert(name)),
            "duplicate label"
        );
        ensure!(
            (1..=MAX_ROWS).contains(&self.min_df),
            "min_df must be 1..={MAX_ROWS}"
        );
        ensure!(self.hidden <= 1024, "hidden must be 0..=1024");
        ensure!((1..=1000).contains(&self.epochs), "epochs must be 1..=1000");
        ensure!(
            (1..=VocabularyLimits::default().max_terms).contains(&self.active_inputs),
            "invalid active_inputs"
        );
        let architecture = match self.hidden {
            0 => Architecture::Logistic,
            hidden => Architecture::Relu { hidden },
        };
        let mut config = classifier::Config::new(architecture, self.labels.len());
        config.epochs = self.epochs;
        config.seed = self.seed;
        config.active_inputs = self.active_inputs;
        if let Some(rate) = self.learning_rate {
            ensure!(rate > 0. && rate <= 1., "learning_rate must be in (0, 1]");
            config.learning_rate = rate;
        }
        Ok(config)
    }

    fn documents(&self, path: &Path) -> Result<rows::Documents> {
        rows::open(path, &self.text, Some((&self.target, &self.labels)))
    }

    fn vocabulary(&self) -> Result<(BinaryVocabulary, Dataset)> {
        let mut docs = self.documents(&self.data.train)?;
        let mut seen = vec![false; self.labels.len()];
        let texts = docs.by_ref().enumerate().map(|(i, row)| {
            let (text, label) = row?;
            ensure!(i < MAX_ROWS, "training exceeds {MAX_ROWS} rows");
            seen[label.context("missing target")?] = true;
            Ok(text)
        });
        let vocab = self
            .features
            .try_fit(texts, self.min_df, VocabularyLimits::default())?;
        let dataset = docs.finish()?;
        ensure!(
            seen.iter().all(|&present| present),
            "every label must occur in training"
        );
        Ok((vocab, dataset))
    }

    fn encode(&self, path: &Path, vocab: &BinaryVocabulary) -> Result<Encoded> {
        let mut docs = self.documents(path)?;
        let mut class_counts = vec![0; self.labels.len()];
        let mut y = Vec::new();
        let texts = docs.by_ref().map(|row| {
            let (text, label) = row?;
            let id = label.context("missing target")?;
            ensure!(y.len() < MAX_ROWS, "split exceeds {MAX_ROWS} rows");
            y.try_reserve(1)?;
            y.push(id);
            class_counts[id] += 1;
            Ok(text)
        });
        let x = vocab.try_transform(texts, MAX_CSR_BYTES)?;
        let dataset = docs.finish()?;
        let split = Split {
            rows: dataset.rows,
            sha256: dataset.sha256,
            class_counts,
            csr: x.summary(),
            empty_rows: x.row_lengths().filter(|&n| n == 0).count(),
        };
        Ok(Encoded { x, y, split })
    }

    fn training(&self, vocab: &BinaryVocabulary, first: &Dataset) -> Result<Encoded> {
        let train = self.encode(&self.data.train, vocab)?;
        ensure!(
            train.split.sha256 == first.sha256 && train.split.rows == first.rows,
            "training CSV changed between vocabulary and encoding passes"
        );
        Ok(train)
    }

    fn run(&self, output: Option<&Path>) -> Result<Report> {
        let config = self.classifier()?;
        ensure!(
            self.data.train.canonicalize()? != self.data.validation.canonicalize()?,
            "training and validation require different files"
        );
        let (vocab, first) = self.vocabulary().context("training CSV")?;
        let terms = vocab.terms().len();
        let term_bytes = vocab.terms().map(str::len).sum::<usize>();
        let trigrams = vocab.terms().filter(|s| s.starts_with('~')).count();
        // Reserve space in the 2 MiB SafeTensors header for nested JSON:
        // terms need only escaped delimiters; label quotes/backslashes can expand 4x.
        let label_bytes = self.labels.iter().map(|s| 4 * s.len() + 5).sum::<usize>();
        ensure!(
            term_bytes + 5 * terms + label_bytes + 1024 <= 2 << 20,
            "classifier names exceed header budget, increase min_df"
        );
        let parameters = Shape {
            features: terms,
            classes: config.classes,
            architecture: config.architecture,
        }
        .parameter_count()?;
        let fit_bytes = config.fit_bytes(usize::try_from(first.rows)?, terms)?;
        ensure!(
            fit_bytes <= MAX_FIT_BYTES,
            "fit requires {fit_bytes} bytes, limit is {MAX_FIT_BYTES}"
        );

        let train = self.training(&vocab, &first).context("training CSV")?;
        let validation = self
            .encode(&self.data.validation, &vocab)
            .context("validation CSV")?;
        ensure!(
            train.split.sha256 != validation.split.sha256,
            "training and validation have identical contents"
        );
        let mut report = Report {
            labels: self.labels.clone(),
            features: self.features,
            min_df: self.min_df,
            terms,
            words: terms - trigrams,
            trigrams,
            term_bytes,
            lookup_bytes: vocab.lookup_bytes(),
            train: train.split,
            validation: validation.split,
            parameters,
            fit_bytes,
            best_epoch: None,
            history: Vec::new(),
            content_sha256: None,
        };
        if let Some(path) = output {
            let names = vocab.into_terms();
            let fit = config.fit(
                (&train.x, &train.y),
                (&validation.x, &validation.y),
                MAX_FIT_BYTES,
            )?;
            report.content_sha256 = Some(fit.model.save(path, &names, &self.labels)?);
            report.best_epoch = Some(fit.best_epoch);
            report.history = fit
                .history
                .into_iter()
                .map(|e| Epoch {
                    epoch: e.epoch,
                    online_loss: e.online_loss,
                    validation_loss: e.validation_loss,
                })
                .collect();
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests;
