//! Native tools for training and using tabular neural networks.

pub mod artifact;
pub mod config;
pub mod data;
pub mod device;
pub mod metrics;
mod model;
mod predict;
mod storage;
pub mod train;
pub use predict::Predictor;
