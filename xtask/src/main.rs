//! Cargo entry point for repository workflows. The library has no dependency
//! on these downloads, documentation tools or benchmark drivers.
mod install;
mod manual;
mod replay;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use serde_json::Value;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Parser)]
#[command(name = "cargo xtask", about = "TabRivet repository tools")]
struct Args {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// List the Make shortcuts for Cargo commands.
    Targets,
    /// Fit and score one bundled Iris classifier.
    Demo,
    /// Prepare the verified UCI Bike Sharing splits and training recipes.
    Bike {
        #[arg(default_value = "data/bike")]
        directory: PathBuf,
    },
    /// Compare interrupted and continuous training on generated data.
    Replay(replay::Args),
    #[command(hide = true)]
    Measure {
        #[arg(trailing_var_arg = true, required = true)]
        command: Vec<std::ffi::OsString>,
    },
    /// Build the searchable multilingual playbook and validate its links.
    Docs,
    /// Fetch the pinned Lean toolchain for the executable proofs.
    InstallLean,
    /// Install the optional accelerator runtime and prepare MSVC if needed.
    InstallTorch,
    /// Execute the Lean specifications against the Rust implementation.
    Proof,
}

fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

fn run(command: &mut Command) -> Result<()> {
    let result = command
        .status()
        .with_context(|| format!("starting {command:?}"))?;
    ensure!(result.success(), "{command:?} failed ({result})");
    Ok(())
}

/// Use Cargo's artifact paths, including custom target directories and .exe.
fn build(name: &str, release: bool) -> Result<PathBuf> {
    let mut cmd = cargo();
    cmd.args([
        "build",
        "--locked",
        "--message-format=json-render-diagnostics",
    ]);
    if release {
        cmd.arg("--release");
    }
    cmd.args([
        if name == "tabrivet" {
            "--bin"
        } else {
            "--example"
        },
        name,
    ]);
    let output = cmd.stderr(std::process::Stdio::inherit()).output()?;
    ensure!(output.status.success(), "cannot build {name}");
    for line in output
        .stdout
        .split(|&c| c == b'\n')
        .filter(|s| !s.is_empty())
    {
        let record: Value = serde_json::from_slice(line)?;
        if record["target"]["name"] == name
            && let Some(path) = record["executable"].as_str()
        {
            return Ok(path.into());
        }
    }
    anyhow::bail!("missing Cargo artifact for {name}")
}

fn output_dir(prefix: &str) -> Result<PathBuf> {
    fs::create_dir_all("runs")?;
    Ok(tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in("runs")?
        .keep())
}

fn demo() -> Result<()> {
    let bin = build("tabrivet", false)?;
    let dir = output_dir("iris.")?;
    let model = dir.join("model/best.safetensors");
    let test = "examples/iris/test.csv";
    run(Command::new(&bin)
        .args(["train", "examples/iris/multiclass.toml", "--quiet", "--run"])
        .arg(dir.join("model")))?;
    run(Command::new(&bin).arg("evaluate").arg(&model).arg(test))?;
    run(Command::new(&bin)
        .arg("predict")
        .arg(model)
        .args([test, "--output"])
        .arg(dir.join("predictions.csv")))
}

fn main() -> Result<()> {
    env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())?;
    match Args::parse().action {
        Action::Targets => {
            for line in include_str!("../../Makefile").lines() {
                if let Some((target, text)) = line.split_once("## ")
                    && let Some((name, _)) = target.split_once(':')
                {
                    println!("  {name:<17} {text}");
                }
            }
            Ok(())
        }
        Action::Demo => demo(),
        Action::Bike { directory } => install::bike(&directory),
        Action::Replay(args) => replay::run(args),
        Action::Measure { command } => replay::measure(&command),
        Action::Docs => manual::build(),
        Action::InstallLean => install::lean(),
        Action::InstallTorch => install::torch(),
        Action::Proof => {
            let paths = env::var_os("PATH").unwrap_or_default();
            let path = env::join_paths(
                std::iter::once(env::current_dir()?.join(".deps/lean/bin"))
                    .chain(env::split_paths(&paths)),
            )?;
            run(cargo().env("PATH", path).args([
                "test",
                "--locked",
                "--lib",
                "lean_",
                "--",
                "--ignored",
            ]))
        }
    }
}
