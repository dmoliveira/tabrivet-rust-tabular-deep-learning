//! Command-line and input checks shared by the guarded Retail comparisons.
pub(super) mod search;

use super::digest;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::path::{Path, PathBuf};

pub(super) const RESULTS: &str = "benchmarks/results";
pub(super) const FLAGS: [&str; 2] = ["--release", "--no-default-features"];
pub(super) const ISOLATION: &str =
    "2b0fea4a093d012e741542c11f587d25f94279d9dd9cef3169f81ccaba9a847d";

#[derive(clap::Args)]
pub(crate) struct Args {
    /// Full Retail extraction from `cargo xtask retail --all-items`. Timing requires 64-bit Unix with ps.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    full: Option<PathBuf>,
    /// Replay the published results or a local run directory offline.
    #[arg(long, num_args = 0..=1, default_missing_value = RESULTS)]
    archive: Option<PathBuf>,
    /// Include all paired readings, rejected attempts and individual latency bins.
    #[arg(long, requires = "archive", conflicts_with = "full")]
    json: bool,
}

impl Args {
    pub(super) fn report(
        self,
        collect: impl FnOnce(&Path) -> Result<PathBuf>,
        replay: impl FnOnce(&Path, bool) -> Result<Value>,
    ) -> Result<Option<Value>> {
        let dir = match self.archive {
            Some(path) => path,
            None => collect(&self.full.context("missing --full")?)?,
        };
        let report = replay(&dir, self.json)?;
        if self.json {
            println!("{report}");
            return Ok(None);
        }
        Ok(Some(report))
    }
}

pub(super) fn check_csv(dir: &Path, hashes: &Value) -> Result<()> {
    for name in ["catalog", "events"] {
        ensure!(
            hashes[name] == digest(&dir.join(format!("{name}.csv")))?,
            "changed {name}.csv in {}",
            dir.display()
        );
    }
    Ok(())
}
