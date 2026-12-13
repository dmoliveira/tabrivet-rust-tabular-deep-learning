use anyhow::Result;
use clap::{Parser, Subcommand};
use tabrivet::{
    config::Config,
    device::{self, Backend},
};

#[derive(Parser)]
#[command(
    name = "tabrivet",
    version,
    about = "Tabular neural networks in Rust with LibTorch"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Probe the selected runtime with a forward and backward pass.
    Doctor {
        #[arg(long, value_enum, default_value = "auto")]
        device: Backend,
    },
    /// Validate a TOML config and resolve input paths.
    Check { config: std::path::PathBuf },
}

fn main() -> Result<()> {
    let result = match Cli::parse().command {
        Command::Doctor { device } => device::doctor(device)?,
        Command::Check { config } => {
            serde_json::to_value(tabrivet::data::inspect(&Config::load(&config)?)?)?
        }
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
