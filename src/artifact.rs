//! Self-contained SafeTensors bundles. The checksum detects accidental damage.
//! Authenticity still depends on a trusted source or a separately signed release.
use crate::{
    config::{Task, Training},
    data::{Cursor, Inputs, Profile},
    device::Backend,
    metrics::Metrics,
    model,
};
#[cfg(feature = "train")]
use crate::{
    model::{AdamW, Tensor},
    storage,
};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "train")]
use safetensors::tensor::{self, TensorView};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
#[cfg(feature = "train")]
use std::{collections::HashMap, io::Write};
use std::{fs::File, io::Read, path::Path};
#[cfg(feature = "torch")]
use tch::{Device, Kind};

const VERSION: u32 = 1;
pub(crate) const MAX_BYTES: u64 = 40 * 1024 * 1024;
pub(crate) const MAX_HEADER: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Validation {
    pub epoch: u32,
    pub metrics: Metrics,
    /// Higher is better. Present only with binary ROC selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc_auc: Option<f64>,
}

impl Validation {
    /// Validation loss used by the minimizer, in the configured units.
    pub fn selection_loss(&self) -> f64 {
        self.roc_auc
            .map_or_else(|| self.metrics.score(), |a| 1. - a)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Progress {
    pub settings: Training,
    pub device: Backend,
    pub inputs: Inputs,
    pub epoch_limit: u32,
    pub completed_epochs: u32,
    pub updates: u64,
    /// Physical batches consumed without an AdamW update, across all epochs.
    #[serde(default, skip_serializing_if = "crate::config::zero")]
    pub skipped_zero_batches: u64,
    /// Last epoch accepted under `settings.min_delta`. A later score can
    /// be slightly lower without replacing this checkpoint.
    pub best: Option<Validation>,
    pub last: Option<Metrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_roc_auc: Option<f64>,
    pub(crate) cursor: Cursor,
}

impl Progress {
    pub fn rows_in_epoch(&self) -> u64 {
        self.cursor.rows()
    }

    // Use the same strict boundary during fitting and checkpoint recovery.
    // Small gains accumulate relative to the selected epoch, not `last`.
    pub(crate) fn improves(&self, candidate: &Metrics, auc: Option<f64>) -> bool {
        self.best.as_ref().is_none_or(|best| {
            self.settings.stopping_rule().improves(
                auc.map_or_else(|| candidate.score(), |a| 1. - a),
                best.selection_loss(),
            )
        })
    }

    pub(crate) fn validate(&self, profile: &Profile) -> Result<()> {
        profile.validate_training(&self.settings)?;
        ensure!(
            self.device != Backend::Auto
                && (self.settings.epochs..=1_000_000).contains(&self.epoch_limit)
                && self.completed_epochs <= self.epoch_limit,
            "invalid epoch or device in checkpoint"
        );
        self.inputs
            .validate_record(profile.schema.task, self.epoch_limit)?;
        let rows = self.inputs.train.rows;
        let ranking = profile.schema.task == Task::Ranking;
        let size = self.settings.batch_size as u64;
        let block = size * self.settings.shuffle_batches as u64;
        let consumed = self.cursor.consumed as u64;
        let start = self.cursor.block_start;
        ensure!(
            start <= rows && consumed <= rows - start && consumed < block,
            "invalid checkpoint cursor"
        );
        let position = self.rows_in_epoch();
        ensure!(
            (position == 0) == (self.cursor.offset == 0)
                && position < rows
                && (position == 0 || self.completed_epochs < self.epoch_limit),
            "invalid checkpoint offset"
        );
        ensure!(
            self.skipped_zero_batches == 0 || self.settings.weight_column.is_some(),
            "skipped batches require a training weight column"
        );
        if ranking {
            let groups = self.inputs.train.groups.context("missing query count")?;
            let done = groups
                .checked_mul(self.completed_epochs.into())
                .and_then(|n| self.updates.checked_sub(n))
                .context("invalid ranking update count")?;
            ensure!(
                done < groups && groups <= rows / 2,
                "invalid ranking group count"
            );
            let local = done % self.settings.shuffle_batches as u64;
            let fits = |n: u64, r: u64| n * 2 <= r && r <= n.saturating_mul(size);
            ensure!(
                fits(local, consumed)
                    && fits(done - local, start)
                    && fits(groups - done, rows - position),
                "invalid ranking group cursor"
            );
        } else {
            ensure!(
                consumed.is_multiple_of(size) && start.is_multiple_of(block),
                "invalid checkpoint cursor"
            );
            let done = rows
                .div_ceil(size)
                .checked_mul(self.completed_epochs as u64)
                .and_then(|n| n.checked_add(position / size));
            ensure!(
                done.is_some()
                    && done == self.updates.checked_add(self.skipped_zero_batches)
                    && self.updates >= u64::from(self.completed_epochs),
                "checkpoint counters disagree"
            );
        }
        ensure!(
            self.best.is_some() == (self.completed_epochs > 0)
                && self.last.is_some() == self.best.is_some()
                && (self.last.is_some() || self.last_roc_auc.is_none()),
            "missing validation history"
        );
        if let (Some(best), Some(last)) = (&self.best, &self.last) {
            self.settings.selection_metric.check(best.roc_auc)?;
            self.settings.selection_metric.check(self.last_roc_auc)?;
            ensure!(
                best.epoch > 0 && best.epoch <= self.completed_epochs,
                "invalid best epoch"
            );
            let stale = self.completed_epochs - best.epoch;
            ensure!(
                !self.improves(last, self.last_roc_auc)
                    && (stale != 0 || (best.metrics == *last && best.roc_auc == self.last_roc_auc))
                    && (self.settings.patience == 0
                        || stale < self.settings.patience
                        || (position == 0 && stale == self.settings.patience)),
                "inconsistent best score or early stopping history"
            );
        }
        for metric in self.last.iter().chain(self.best.iter().map(|v| &v.metrics)) {
            metric.validate_record(&profile.schema, &self.inputs.validation)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    pub version: u32,
    pub profile: Profile,
    pub progress: Option<Progress>,
}

impl Header {
    #[cfg(feature = "train")]
    pub(crate) fn new(profile: Profile, progress: Option<Progress>) -> Self {
        Self {
            version: VERSION,
            profile,
            progress,
        }
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.version == VERSION,
            "unsupported model format {}",
            self.version
        );
        self.profile.validate()?;
        if let Some(progress) = &self.progress {
            progress.validate(&self.profile)?;
        }
        Ok(())
    }

    fn groups(&self) -> Vec<&'static str> {
        let mut names = vec!["model"];
        if let Some(p) = &self.progress {
            names.extend(["adam.first", "adam.second"]);
            if p.best.is_some() {
                names.push("best");
            }
        }
        names
    }
}

#[cfg(feature = "train")]
pub(crate) struct Loaded {
    pub header: Header,
    pub content_sha256: String,
    pub weights: Vec<Tensor>,
    pub optimizer: Option<AdamW>,
    pub best: Option<Vec<Tensor>>,
}

pub(crate) fn digest_start(metadata: &str) -> Sha256 {
    let mut hash = Sha256::new();
    hash.update(b"tabrivet-v1\0");
    hash.update((metadata.len() as u64).to_le_bytes());
    hash.update(metadata.as_bytes());
    hash
}

pub(crate) fn digest_tensor(hash: &mut Sha256, name: &str, raw: &[u8]) -> Result<()> {
    let second = name.starts_with("adam.second.");
    ensure!(
        raw.as_chunks::<4>().0.iter().all(|b| {
            let x = f32::from_le_bytes(*b);
            x.is_finite() && (!second || x >= 0.)
        }),
        "non-finite tensor or negative second moment: {name}"
    );
    hash.update((name.len() as u64).to_le_bytes());
    hash.update(name.as_bytes());
    hash.update((raw.len() as u64).to_le_bytes());
    hash.update(raw);
    Ok(())
}

#[cfg(feature = "train")]
pub(crate) fn save(
    path: &Path,
    header: &Header,
    weights: &[Tensor],
    optimizer: Option<&AdamW>,
    best: Option<&[Tensor]>,
) -> Result<String> {
    save_with(path, header, weights, optimizer, best, |_| Ok(()))
}

/// A search can bind the new digest and the fallback generation before
/// publishing a checkpoint. Keep the actual artifact format independent of
/// the search, so an identical standalone fit produces identical contents.
#[cfg(feature = "train")]
pub(crate) fn save_with(
    path: &Path,
    header: &Header,
    weights: &[Tensor],
    optimizer: Option<&AdamW>,
    best: Option<&[Tensor]>,
    before_commit: impl FnOnce(&str) -> Result<()>,
) -> Result<String> {
    header.validate()?;
    let metadata = serde_json::to_string(header)?;
    let mut hash = digest_start(&metadata);
    let layout = model::shapes(&header.profile);
    let mut groups = vec![weights];
    if let Some(o) = optimizer {
        groups.extend([o.first.as_slice(), o.second.as_slice()]);
    }
    if let Some(b) = best {
        groups.push(b);
    }
    ensure!(
        optimizer.is_some() == header.progress.is_some() && groups.len() == header.groups().len(),
        "incomplete state for model format"
    );
    let mut owned = Vec::new();
    for (prefix, group) in header.groups().iter().zip(groups) {
        ensure!(layout.len() == group.len(), "incomplete tensor group");
        for ((key, shape), value) in layout.iter().zip(group) {
            let name = format!("{prefix}.{key}");
            #[cfg(feature = "torch")]
            let raw = {
                ensure!(
                    value.kind() == Kind::Float && &value.size() == shape,
                    "invalid shape for {name}"
                );
                let cpu = value.f_detach()?.f_to_device(Device::Cpu)?.f_contiguous()?;
                let mut raw = vec![0; cpu.numel() * 4];
                cpu.f_copy_data_u8(&mut raw, cpu.numel())?;
                raw
            };
            #[cfg(not(feature = "torch"))]
            let raw: Vec<u8> = value.iter().flat_map(|v| v.to_le_bytes()).collect();
            digest_tensor(&mut hash, &name, &raw)?;
            owned.push((
                name,
                shape.iter().map(|&n| n as usize).collect::<Vec<_>>(),
                raw,
            ));
        }
    }
    let content_sha256 = hex::encode(hash.finalize());
    let bytes = encode_tensors("tabrivet", metadata, &content_sha256, &owned)?;
    storage::atomic(path, true, |file| {
        file.write_all(&bytes)?;
        before_commit(&content_sha256)
    })?;
    Ok(content_sha256)
}

#[cfg(feature = "train")]
pub(crate) fn encode_tensors(
    kind: &str,
    metadata: String,
    content_sha256: &str,
    owned: &[(String, Vec<usize>, Vec<u8>)],
) -> Result<Vec<u8>> {
    let mut views = Vec::with_capacity(owned.len());
    for (name, shape, raw) in owned {
        views.push((
            name.as_str(),
            TensorView::new(Dtype::F32, shape.clone(), raw)?,
        ));
    }
    let info = HashMap::from([
        (kind.to_owned(), metadata),
        ("sha256".to_owned(), content_sha256.to_owned()),
    ]);
    let bytes = tensor::serialize(views, Some(info))?;
    ensure!(
        u64::from_le_bytes(bytes[..8].try_into()?) <= MAX_HEADER,
        "SafeTensors header too large, reduce vocabulary or column names"
    );
    ensure!(
        bytes.len() as u64 <= MAX_BYTES,
        "artifact exceeds local size limit"
    );
    Ok(bytes)
}

/// Verified bytes borrow one bounded buffer. No consumer sees a tensor until
/// all groups, including any optimizer state, have passed the same checks.
pub(crate) struct Verified<'a> {
    pub header: Header,
    pub content_sha256: String,
    pub groups: Vec<Vec<&'a [u8]>>,
}

pub(crate) fn with_verified<T>(
    path: &Path,
    read: impl FnOnce(Verified<'_>) -> Result<T>,
) -> Result<T> {
    let bytes = read_bounded(path, MAX_BYTES, MAX_HEADER)?;
    read(verify_bytes(&bytes)?)
}

fn verify_bytes(bytes: &[u8]) -> Result<Verified<'_>> {
    let (_, metadata) = SafeTensors::read_metadata(bytes).context("invalid SafeTensors header")?;
    let info = metadata
        .metadata()
        .as_ref()
        .context("missing model metadata")?;
    let raw_header = info.get("tabrivet").with_context(|| {
        if info.contains_key("tabrivet_sparse_classifier") {
            "expected a tabular model; for a text classifier use `text inspect`"
        } else if info.contains_key("tabrivet_multi_binary") {
            "for a multi-output binary model use `multi-binary predict` or `multi-binary evaluate`"
        } else {
            "not a TabRivet artifact"
        }
    })?;
    let expected = info.get("sha256").context("missing artifact checksum")?;
    let header: Header = serde_json::from_str(raw_header).context("invalid model metadata")?;
    header.validate()?;
    let data = SafeTensors::deserialize(bytes)?;
    let layout = model::shapes(&header.profile);
    let prefixes = header.groups();
    ensure!(
        data.len() == layout.len() * prefixes.len(),
        "mismatched tensor count"
    );
    let mut hash = digest_start(raw_header);
    let mut groups = vec![];
    for prefix in &prefixes {
        let mut group = Vec::with_capacity(layout.len());
        for (key, shape) in &layout {
            let name = format!("{prefix}.{key}");
            let view = data.tensor(&name)?;
            ensure!(
                view.dtype() == Dtype::F32
                    && view
                        .shape()
                        .iter()
                        .copied()
                        .eq(shape.iter().map(|&n| n as usize)),
                "invalid tensor type or shape for {name}"
            );
            digest_tensor(&mut hash, &name, view.data())?;
            group.push(view.data());
        }
        groups.push(group);
    }
    let content_sha256 = hex::encode(hash.finalize());
    ensure!(content_sha256 == *expected, "artifact checksum mismatch");
    Ok(Verified {
        header,
        content_sha256,
        groups,
    })
}

/// Check the size on the same handle used to read the payload.
pub(crate) fn open_bounded(path: &Path, max_bytes: u64) -> Result<(File, u64)> {
    let file = File::open(path).with_context(|| format!("cannot open model {}", path.display()))?;
    let stat = file.metadata()?;
    ensure!(
        stat.is_file() && (8..=max_bytes).contains(&stat.len()),
        "invalid artifact size"
    );
    Ok((file, stat.len()))
}

/// Bound both the file read and the metadata parser before deserializing.
pub(crate) fn read_bounded(path: &Path, max_bytes: u64, max_header: u64) -> Result<Vec<u8>> {
    let (file, size) = open_bounded(path, max_bytes)?;
    let mut bytes = Vec::with_capacity(size as usize);
    file.take(size + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 == size, "file changed during read");
    let header_len = u64::from_le_bytes(bytes[..8].try_into()?);
    ensure!(header_len <= max_header, "SafeTensors header too large");
    Ok(bytes)
}

#[cfg(feature = "torch")]
impl Verified<'_> {
    pub fn weights(&self) -> Result<Vec<Tensor>> {
        make_tensors(&self.header.profile, &self.groups[0])
    }
}

#[cfg(feature = "torch")]
fn make_tensors(profile: &Profile, group: &[&[u8]]) -> Result<Vec<Tensor>> {
    group
        .iter()
        .zip(model::shapes(profile))
        .map(|(buf, (_, shape))| Ok(Tensor::f_from_data_size(buf, &shape, Kind::Float)?))
        .collect()
}

#[cfg(all(feature = "train", not(feature = "torch")))]
fn make_tensors(_: &Profile, group: &[&[u8]]) -> Result<Vec<Tensor>> {
    Ok(group
        .iter()
        .map(|buf| {
            buf.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        })
        .collect())
}

#[cfg(feature = "train")]
pub(crate) fn load(path: &Path) -> Result<Loaded> {
    with_verified(path, |state| {
        let Verified { header, groups, .. } = state;
        let mut tensors = groups.iter().map(|g| make_tensors(&header.profile, g));
        let weights = tensors.next().context("missing weights")??;
        let optimizer = if header.progress.is_some() {
            Some(AdamW {
                first: tensors.next().context("missing first moment")??,
                second: tensors.next().context("missing second moment")??,
            })
        } else {
            None
        };
        let best = tensors.next().transpose()?;
        Ok(Loaded {
            header,
            content_sha256: state.content_sha256,
            weights,
            optimizer,
            best,
        })
    })
}

/// Verified artifact identity. The digest covers the TabRivet header and
/// each named tensor in schema order, independent of container key order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Inspection {
    #[serde(flatten)]
    pub header: Header,
    pub content_sha256: String,
}

/// Verify a tabular prediction bundle or training checkpoint without
/// constructing a predictor. This reads the complete file. For a sparse
/// text classifier, use [`crate::text::inspect`] instead.
///
/// ```no_run
/// let info = tabrivet::artifact::inspect("runs/flowers/latest.safetensors".as_ref())?;
/// println!("Model ID: {}", info.content_sha256);
/// if let Some(progress) = info.header.progress {
///     println!("{} completed epochs", progress.completed_epochs);
/// }
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn inspect(path: &Path) -> Result<Inspection> {
    with_verified(path, |state| Ok(state.into()))
}

impl From<Verified<'_>> for Inspection {
    fn from(state: Verified<'_>) -> Self {
        Self {
            header: state.header,
            content_sha256: state.content_sha256,
        }
    }
}

/// Snapshot the same bounded buffer we checked, without reopening the source
/// or decoding a second copy of the tensors.
#[cfg(feature = "train")]
pub(crate) fn copy_verified(path: &Path, to: &Path) -> Result<Inspection> {
    let bytes = read_bounded(path, MAX_BYTES, MAX_HEADER)?;
    let info = verify_bytes(&bytes)?;
    storage::atomic(to, false, |file| Ok(file.write_all(&bytes)?))?;
    Ok(info.into())
}

#[cfg(test)]
mod recovery_tests {
    use super::*;
    use crate::{Config, data};

    #[test]
    fn validates_history_even_when_the_selection_loss_is_finite() -> Result<()> {
        let cfg = Config::load(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/iris/multiclass.toml"),
        )?;
        let scan = data::inspect(&cfg)?;
        let metrics = Metrics::Classification {
            rows: scan.inputs.validation.rows,
            log_loss: 0.25,
            accuracy: 0.9,
            macro_f1: 0.9,
        };
        let steps = scan
            .inputs
            .train
            .rows
            .div_ceil(cfg.training.batch_size as u64);
        let valid = Progress {
            device: Backend::Cpu,
            settings: Training {
                patience: 1,
                ..cfg.training
            },
            inputs: scan.inputs,
            epoch_limit: cfg.training.epochs,
            completed_epochs: 2,
            updates: 2 * steps,
            skipped_zero_batches: 0,
            best: Some(Validation {
                epoch: 1,
                roc_auc: None,
                metrics: metrics.clone(),
            }),
            last: Some(metrics),
            last_roc_auc: None,
            cursor: Cursor::default(),
        };
        // A tie preserves the earlier winner. Patience expires exactly here.
        valid.validate(&scan.profile)?;
        let mut weighted = valid.clone();
        weighted.updates -= 1;
        weighted.skipped_zero_batches = 1;
        assert!(weighted.validate(&scan.profile).is_err());
        weighted.settings.weight_column = Some("w".into());
        weighted.validate(&scan.profile)?;
        weighted.skipped_zero_batches = u64::MAX;
        assert!(weighted.validate(&scan.profile).is_err());
        weighted.updates = 1;
        weighted.skipped_zero_batches = 2 * steps - 1;
        assert!(weighted.validate(&scan.profile).is_err());
        let mut past_stop = valid.clone();
        past_stop.cursor.consumed = cfg.training.batch_size;
        past_stop.cursor.offset = 1;
        past_stop.updates += 1;
        assert!(past_stop.validate(&scan.profile).is_err());
        let mut impossible = valid.clone();
        if let Some(Metrics::Classification { accuracy, .. }) = &mut impossible.last {
            *accuracy = 1.1;
        }
        assert!(impossible.validate(&scan.profile).is_err());
        let mut missed_best = valid.clone();
        let set_loss = |p: &mut Progress, loss| {
            if let Some(Metrics::Classification { log_loss, .. }) = &mut p.last {
                *log_loss = loss;
            }
        };
        set_loss(&mut missed_best, 0.125);
        assert!(missed_best.validate(&scan.profile).is_err());
        // 0.25 - 0.125 is exact. Equality may leave epoch one selected,
        // but a one-ULP drop below that boundary must replace it.
        missed_best.settings.min_delta = 0.125;
        missed_best.validate(&scan.profile)?;
        set_loss(&mut missed_best, 0.125_f64.next_down());
        assert!(missed_best.validate(&scan.profile).is_err());
        let mut duplicate = valid;
        duplicate
            .inputs
            .validation
            .sha256
            .clone_from(&duplicate.inputs.train.sha256);
        assert!(duplicate.validate(&scan.profile).is_err());
        Ok(())
    }

    #[test]
    fn only_second_moments_require_nonnegative_elements() -> Result<()> {
        let mut hash = Sha256::new();
        let raw = (-1.0_f32).to_le_bytes();
        digest_tensor(&mut hash, "model.output.bias", &raw)?;
        digest_tensor(&mut hash, "adam.first.output.bias", &raw)?;
        assert!(digest_tensor(&mut hash, "adam.second.output.bias", &raw).is_err());
        Ok(())
    }
}

#[cfg(all(test, feature = "torch"))]
mod tests {
    use super::*;
    use crate::{
        config::{Model, Schema},
        data::Scale,
        model::Network,
    };
    use std::fs;

    #[test]
    fn valid_weights_reload_and_a_changed_byte_fails() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("model.safetensors");
        let s = Scale {
            mean: 2.5,
            std: 1.3,
        };
        let schema = Schema::new(Task::Regression, "y", vec!["x".into()]);
        let profile = Profile {
            schema,
            model: Model::default(),
            columns: vec![s],
            target: s,
            vocabularies: vec![],
            piecewise_edges: vec![],
        };
        let net = Network::new(&profile, 10, Device::Cpu)?;
        let header = Header::new(profile, None);
        save(&path, &header, &net.weights, None, None)?;
        let original = load(&path)?;
        assert_eq!(original.header, header);
        for (a, b) in net.weights.iter().zip(original.weights) {
            assert!(a.f_equal(&b)?);
        }
        let mut raw = fs::read(&path)?;
        let last = raw.len() - 1;
        raw[last - 3] ^= 1;
        fs::write(&path, &raw)?;
        assert!(inspect(&path).unwrap_err().to_string().contains("checksum"));
        for boundary in [0, 7, 8, 12, raw.len() / 2, last] {
            fs::write(&path, &raw[..boundary])?;
            assert!(inspect(&path).is_err());
        }
        Ok(())
    }
}
