use super::{Scoring, index_limit, print_measured};
use anyhow::{Result, ensure};
use clap::Args;
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{Backend, Config, Predictor, features::SuffixModel};

#[derive(Args)]
pub(super) struct Fit {
    /// YAML or TOML. List event IDs oldest first in schema.categorical.
    config: PathBuf,
    /// Maximum suffix length (0 = popularity only). Defaults to all event columns.
    #[arg(long)]
    order: Option<usize>,
    /// Maximum packed count tables, excluding fit workspace and file headers.
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u8).range(1..=64))]
    max_index_mib: u8,
    /// New SafeTensors file.
    #[arg(long, short)]
    output: PathBuf,
}

impl Fit {
    pub(super) fn run(self) -> Result<()> {
        let start = Instant::now();
        let config = Config::load(&self.config)?;
        let order = self.order.unwrap_or(config.schema.categorical.len());
        let counts = SuffixModel::fit_csv(
            &config.data.train,
            &config.schema,
            order,
            index_limit(self.max_index_mib.into())?,
        )?;
        let fit = start.elapsed().as_secs_f64();
        let sha = counts.save(&self.output)?;
        print_measured(
            json!({
                "output": self.output, "content_sha256": sha, "source": counts.source(),
                "states": counts.states(), "order": order, "contexts": counts.contexts(),
                "nonzeros": counts.nonzeros(), "index_bytes": counts.storage_bytes(),
                "artifact_bytes": self.output.metadata()?.len(),
                "fit_seconds": fit,
            }),
            start,
        )
    }
}

#[derive(Args)]
pub(super) struct Predict {
    /// SafeTensors file from fit-history.
    history: PathBuf,
    /// Input CSV. The next event may be omitted.
    #[arg(value_parser = crate::input_path())]
    input: PathBuf,
    /// Positive pseudocount contributed by the shorter history at each depth.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    strength: u32,
    /// Optional classifier with the same ordered event columns, target and classes.
    #[arg(long)]
    network: Option<PathBuf>,
    /// Fraction from history counts when blending (default 0.25, 0 = network alone).
    #[arg(long, requires = "network")]
    weight: Option<f64>,
    #[arg(long, default_value_t = 512)]
    batch_size: usize,
    /// CPU threads per scoring stage.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(i32).range(1..=256))]
    threads: i32,
    /// New CSV with one prediction and all class probabilities per input row.
    #[arg(long, short)]
    output: PathBuf,
}

impl Predict {
    pub(super) fn run(self) -> Result<()> {
        let start = Instant::now();
        let (counts, sha256) = SuffixModel::load_with_digest(&self.history, 64 << 20)?;
        let net = self
            .network
            .map(|model| {
                Scoring {
                    model,
                    input: self.input.clone(),
                    device: Backend::Cpu,
                    batch_size: self.batch_size,
                    threads: self.threads,
                }
                .predictor()
            })
            .transpose()?;
        #[cfg(not(feature = "torch"))]
        let counts = match &net {
            Some(model) => counts.with_shared_threads(model),
            None => counts.with_threads(self.threads as usize)?,
        };
        #[cfg(feature = "torch")]
        let counts = counts.with_threads(self.threads as usize)?;
        let weight = if net.is_some() {
            self.weight.unwrap_or(0.25)
        } else {
            1.
        };
        ensure!(
            (0.0..=1.).contains(&weight),
            "expected history weight in [0, 1]"
        );
        let load = start.elapsed().as_secs_f64();
        let begin = Instant::now();
        let rows = counts.predict_csv(
            &self.input,
            &self.output,
            self.strength,
            self.batch_size,
            net.as_ref().map(|n| (n, weight)),
        )?;
        let predict = begin.elapsed().as_secs_f64();
        print_measured(
            json!({
                "rows": rows, "output": self.output, "load_seconds": load, "predict_seconds": predict,
                "source": counts.source(), "index_bytes": counts.storage_bytes(),
                "history_content_sha256": sha256,
                "order": counts.order(), "strength": self.strength, "weight": weight,
                "network_content_sha256": net.as_ref().map(Predictor::content_sha256),
                "batch_size": self.batch_size, "threads": self.threads,
            }),
            start,
        )
    }
}
