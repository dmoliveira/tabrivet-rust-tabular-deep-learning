//! Discover and probe compute devices. Explicit requests never silently fall back.
#[cfg(feature = "torch")]
use anyhow::ensure;
use anyhow::{Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
#[cfg(feature = "torch")]
use tch::{Cuda, Device, Kind, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    #[cfg_attr(feature = "torch", doc = "Prefer CUDA, then MPS, then CPU.")]
    #[cfg_attr(not(feature = "torch"), doc = "Use CPU in this standalone build.")]
    Auto,
    Cpu,
    /// PyTorch Metal Performance Shaders on a supported Mac.
    #[cfg_attr(not(feature = "torch"), value(skip))]
    Mps,
    /// First visible CUDA device.
    #[cfg_attr(not(feature = "torch"), value(skip))]
    Cuda,
}

#[cfg(not(feature = "torch"))]
impl Backend {
    pub fn resolve(self) -> Result<Self> {
        match self {
            Self::Cpu | Self::Auto => Ok(Self::Cpu),
            _ => bail!("this native Rust build supports CPU devices only"),
        }
    }
}

#[cfg(all(feature = "train", not(feature = "torch")))]
pub fn doctor(request: Backend) -> Result<serde_json::Value> {
    let backend = request.resolve()?;
    crate::model::gradient_check()?;
    Ok(serde_json::json!({
        "tabrivet": env!("CARGO_PKG_VERSION"), "engine": "rust",
        "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
        "selected": backend, "cpu": true, "cuda": false, "mps": false,
        "gradient_check": "passed"
    }))
}

#[cfg(feature = "torch")]
impl Backend {
    pub fn resolve(self) -> Result<Self> {
        match self {
            Self::Cpu => Ok(Self::Cpu),
            Self::Auto if Cuda::is_available() => Ok(Self::Cuda),
            Self::Auto if tch::utils::has_mps() => Ok(Self::Mps),
            Self::Auto => Ok(Self::Cpu),
            Self::Cuda if !Cuda::is_available() => {
                bail!("CUDA unavailable. Use cpu or install a matching CUDA LibTorch build.")
            }
            Self::Mps if !tch::utils::has_mps() => {
                bail!("MPS unavailable. Use cpu or a supported Apple Silicon runtime.")
            }
            backend => Ok(backend),
        }
    }

    pub(crate) fn device(self) -> Result<Device> {
        Ok(match self.resolve()? {
            Self::Cpu => Device::Cpu,
            Self::Mps => Device::Mps,
            Self::Cuda => Device::Cuda(0),
            Self::Auto => unreachable!("auto resolves to a concrete device"),
        })
    }
}

/// This is a smoke test of the selected backend, not a hardware certification.
#[cfg(feature = "torch")]
pub fn doctor(request: Backend) -> Result<serde_json::Value> {
    let backend = request.resolve()?;
    let device = backend.device()?;
    let x = Tensor::f_ones([2, 2], (Kind::Float, device))?.f_set_requires_grad(true)?;
    let y = x.f_matmul(&x)?.f_sum(Kind::Float)?;
    y.f_backward()?;
    ensure!(
        y.f_double_value(&[])? == 8. && x.grad().f_double_value(&[0, 0])? == 4.,
        "matrix or gradient self-check failed"
    );
    Ok(serde_json::json!({
        "tabrivet": env!("CARGO_PKG_VERSION"), "engine": "torch", "libtorch_target": "2.15.0",
        "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
        "selected": backend, "cpu": true, "cuda": Cuda::is_available(),
        "mps": tch::utils::has_mps(), "gradient_check": "passed"
    }))
}
