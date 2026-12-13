//! Shared network layout for training, inference and artifact validation.
use crate::data::Profile;

pub(crate) mod row;
#[cfg(not(feature = "torch"))]
pub(crate) use row::RowNetwork as Network;
#[cfg(feature = "torch")]
mod torch;
#[cfg(feature = "torch")]
pub(crate) use torch::{AdamW, Network};

pub(crate) fn shapes(profile: &Profile) -> Vec<(String, Vec<i64>)> {
    let width = profile.model.width as i64;
    let mut shapes = vec![];
    let mut add_layer = |name: &str, inputs: i64, outputs: i64| {
        shapes.push((format!("{name}.weight"), vec![outputs, inputs]));
        shapes.push((format!("{name}.bias"), vec![outputs]));
    };
    add_layer("input", 2 * profile.columns.len() as i64, width);
    for i in 0..profile.model.blocks {
        add_layer(&format!("block.{i}"), width, width);
    }
    add_layer("output", width, profile.schema.outputs() as i64);
    shapes
}
