use super::*;
use crate::artifact;
use safetensors::{Dtype, SafeTensors};
use sha2::Digest;

// A distinct metadata key keeps scalar readers from silently treating the
// independent logits as a softmax or returning only the first response.
const KEY: &str = "tabrivet_multi_binary";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Checkpoint {
    pub version: u32,
    pub profile: Profile,
    pub targets: Vec<Target>,
    pub epoch: u32,
    pub selection: SelectionMetric,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoded_rmse: Option<DecodedRmse>,
}

impl Checkpoint {
    fn layout(&self) -> Result<Vec<(String, Vec<i64>)>> {
        ensure!(
            self.version == 1 && self.epoch > 0,
            "invalid multi-binary checkpoint version or epoch"
        );
        validate_targets(&self.profile.schema, &self.targets, None)?;
        if let Some(spec) = &self.decoded_rmse {
            spec.validate(&self.profile.schema, &self.targets, None, self.selection)?;
        }
        validate_profile(&self.profile, self.targets.len())?;
        Ok(crate::model::output_shapes(
            &self.profile,
            self.targets.len(),
        ))
    }

    #[cfg(all(feature = "train", not(feature = "torch")))]
    pub(super) fn save(&self, path: &Path, weights: &[Vec<f32>]) -> Result<()> {
        self.publish(path, weights, false)
    }

    #[cfg(all(feature = "train", not(feature = "torch")))]
    pub(super) fn publish(&self, path: &Path, weights: &[Vec<f32>], replace: bool) -> Result<()> {
        use std::io::Write;
        let layout = self.layout()?;
        ensure!(
            layout.len() == weights.len(),
            "incomplete multi-binary network"
        );
        let metadata = serde_json::to_string(self)?;
        let mut hash = artifact::digest_start(&metadata);
        let mut tensors = Vec::with_capacity(layout.len());
        for ((name, shape), values) in layout.into_iter().zip(weights) {
            let raw: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            artifact::digest_tensor(&mut hash, &name, &raw)?;
            tensors.push((name, shape.into_iter().map(|d| d as usize).collect(), raw));
        }
        let bytes =
            artifact::encode_tensors(KEY, metadata, &hex::encode(hash.finalize()), &tensors)?;
        crate::storage::atomic(path, replace, |file| Ok(file.write_all(&bytes)?))
    }
}

impl Predictor {
    /// Verify the checksum, schema and output dimensions before scoring.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = artifact::read_bounded(path, artifact::MAX_BYTES, artifact::MAX_HEADER)?;
        let (_, metadata) = SafeTensors::read_metadata(&bytes)?;
        let info = metadata
            .metadata()
            .as_ref()
            .context("missing model metadata")?;
        let raw = info
            .get(KEY)
            .context("expected a multi-binary checkpoint")?;
        let stored: Checkpoint = serde_json::from_str(raw)?;
        let layout = stored.layout()?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        ensure!(
            tensors.len() == layout.len(),
            "invalid multi-binary layer count"
        );
        let mut hash = artifact::digest_start(raw);
        let mut group = Vec::with_capacity(layout.len());
        for (name, shape) in layout {
            let tensor = tensors.tensor(&name)?;
            ensure!(
                tensor.dtype() == Dtype::F32
                    && tensor
                        .shape()
                        .iter()
                        .copied()
                        .eq(shape.into_iter().map(|n| n as usize)),
                "invalid multi-binary tensor: {name}"
            );
            artifact::digest_tensor(&mut hash, &name, tensor.data())?;
            group.push(tensor.data());
        }
        ensure!(
            info.get("sha256") == Some(&hex::encode(hash.finalize())),
            "multi-binary checksum mismatch"
        );
        Ok(Self {
            network: RowNetwork::pack_group(&group),
            profile: stored.profile,
            targets: stored.targets,
            epoch: stored.epoch,
            selection: stored.selection,
            decoded: stored.decoded_rmse,
        })
    }
}
