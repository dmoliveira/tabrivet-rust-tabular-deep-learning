mod wizard;
use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use serde_json::json;
use std::path::PathBuf;
#[cfg(feature = "torch")]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use tabrivet::{Predictor, artifact, config::Config, data, device::Backend};
#[cfg(feature = "torch")]
use tabrivet::{
    device,
    train::{self, Options},
};

#[derive(Parser)]
#[command(name = "tabrivet", version)]
#[cfg_attr(
    not(feature = "torch"),
    command(about = "Verify, evaluate and predict with tabular neural networks on CPU")
)]
#[cfg_attr(
    feature = "torch",
    command(
        about = "Train and apply tabular neural networks in native Rust with LibTorch",
        long_about = "Train, resume and evaluate neural networks on numeric CSV files.\nResults go to stdout as JSON. Training progress goes to stderr."
    )
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[cfg(feature = "torch")]
#[derive(Args)]
struct RunArgs {
    /// Override the configured device.
    #[arg(long, value_enum)]
    device: Option<Backend>,
    /// Pause after this many additional optimizer updates.
    #[arg(long)]
    max_steps: Option<u64>,
    /// Suppress training progress on stderr.
    #[arg(long, short)]
    quiet: bool,
}

#[cfg(feature = "torch")]
impl RunArgs {
    fn options<'a>(&self, stop: &'a AtomicBool) -> Options<'a> {
        Options {
            device: self.device,
            max_steps: self.max_steps,
            interrupt: Some(stop),
            verbose: !self.quiet,
        }
    }
}

#[derive(Args)]
struct Scoring {
    /// Path to best.safetensors or a checkpoint with current weights.
    model: PathBuf,
    /// Input CSV file with a header.
    input: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[arg(long, default_value_t = 512)]
    batch_size: usize,
    /// LibTorch CPU compute threads. Match training for repeatable evaluation.
    #[cfg(feature = "torch")]
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(i32).range(1..=256))]
    threads: i32,
}

impl Scoring {
    fn predictor(&self) -> Result<Predictor> {
        // A fresh scoring process would otherwise inherit the host's thread count.
        // Keep process-wide settings out of library calls.
        #[cfg(feature = "torch")]
        tch::set_num_threads(self.threads);
        Predictor::load(&self.model, self.device)
    }
}

#[derive(Subcommand)]
enum Command {
    /// Create a TOML template, optionally with guided prompts.
    Init(wizard::Init),
    /// Probe the selected runtime with a forward and backward pass.
    #[cfg(feature = "torch")]
    Doctor {
        #[arg(long, value_enum, default_value = "auto")]
        device: Backend,
    },
    /// Validate the TOML config and both CSV files without training.
    Check { config: PathBuf },
    /// Start a new run with a TOML config.
    #[cfg(feature = "torch")]
    Train {
        config: PathBuf,
        /// New output directory for model, checkpoints and logs.
        #[arg(long)]
        run: PathBuf,
        /// Fine-tune compatible weights and preprocessing with a fresh optimizer.
        #[arg(long)]
        from: Option<PathBuf>,
        #[command(flatten)]
        options: RunArgs,
    },
    /// Continue a run using its saved optimizer, data order and counters.
    #[cfg(feature = "torch")]
    Resume {
        run: PathBuf,
        /// Extend the total epoch limit.
        #[arg(long)]
        epochs: Option<u32>,
        #[command(flatten)]
        options: RunArgs,
    },
    /// Score a labeled CSV in bounded batches.
    Evaluate(Scoring),
    /// Write a new CSV of predictions in input order.
    Predict {
        #[command(flatten)]
        scoring: Scoring,
        /// Output CSV, must not exist.
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Verify an artifact and display its profile and any training state.
    Inspect { model: PathBuf },
}

#[cfg(feature = "torch")]
fn interrupt_flag() -> Result<Arc<AtomicBool>> {
    let stop = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&stop);
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
    Ok(stop)
}

fn main() -> Result<()> {
    let result = match Cli::parse().command {
        Command::Init(options) => options.write()?,
        #[cfg(feature = "torch")]
        Command::Doctor { device } => device::doctor(device)?,
        Command::Check { config } => serde_json::to_value(data::inspect(&Config::load(&config)?)?)?,
        #[cfg(feature = "torch")]
        Command::Train {
            config,
            run,
            from,
            options,
        } => {
            let stop = interrupt_flag()?;
            serde_json::to_value(train::train(
                &Config::load(&config)?,
                &run,
                from.as_deref(),
                options.options(&stop),
            )?)?
        }
        #[cfg(feature = "torch")]
        Command::Resume {
            run,
            epochs,
            options,
        } => {
            let stop = interrupt_flag()?;
            serde_json::to_value(train::resume(&run, epochs, options.options(&stop))?)?
        }
        Command::Inspect { model } => serde_json::to_value(artifact::inspect(&model)?)?,
        Command::Evaluate(s) => {
            let predictor = s.predictor()?;
            serde_json::to_value(predictor.evaluate(&s.input, s.batch_size)?)?
        }
        Command::Predict { scoring: s, output } => {
            let predictor = s.predictor()?;
            let rows = predictor.predict_csv(&s.input, &output, s.batch_size)?;
            json!({"rows":rows,"output":output})
        }
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
