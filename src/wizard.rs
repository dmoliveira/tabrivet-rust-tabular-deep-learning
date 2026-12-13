//! Generate an ordinary editable config. The guided form needs no TUI runtime.
use anyhow::{Result, ensure};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
};
use tabrivet::config::{Config, Data, FORMAT, Schema, Task};

#[derive(Args)]
pub struct Init {
    /// New .yaml, .yml or .toml file. CSV paths are relative to this file.
    #[arg(default_value = "tabrivet.toml")]
    path: PathBuf,
    /// Prompt for each field. Press Enter to keep a suggested value.
    #[arg(short, long)]
    interactive: bool,
    #[arg(long, value_enum, default_value = "regression")]
    task: Task,
    #[arg(long, default_value = "train.csv")]
    train: String,
    #[arg(long, default_value = "validation.csv")]
    validation: String,
    #[arg(long, default_value = "target")]
    target: String,
    /// Comma-separated numeric input column names.
    #[arg(long, default_value = "feature_a,feature_b")]
    features: String,
    /// Number of classes for a multiclass task.
    #[arg(long)]
    classes: Option<usize>,
    /// Comma-separated text features. Use --features '' for text-only data.
    #[arg(long, value_delimiter = ',')]
    categorical: Vec<String>,
    /// Query column for ranking.
    #[arg(long)]
    group: Option<String>,
    /// Probability for a quantile model.
    #[arg(long)]
    quantile: Option<f64>,
}

impl Init {
    pub fn write(self) -> Result<Value> {
        let mut input = io::stdin().lock();
        let mut field = |label: &str, default: &str| -> Result<String> {
            if !self.interactive {
                return Ok(default.to_string());
            }
            eprint!("{label} [{default}] ");
            io::stderr().flush()?;
            let mut line = String::new();
            ensure!(
                input.read_line(&mut line)? > 0,
                "input ended, no config written"
            );
            Ok(if line.trim().is_empty() {
                default.to_string()
            } else {
                line.trim().to_string()
            })
        };
        let task = field(
            "Task (regression, quantile, binary, multiclass, ranking)",
            self.task.to_possible_value().unwrap().get_name(),
        )?;
        let task = Task::from_str(&task, true).map_err(anyhow::Error::msg)?;
        let train = field("Training CSV", &self.train)?.into();
        let validation = field("Validation CSV", &self.validation)?.into();
        let target = field("Target column", &self.target)?;
        let names = field("Numeric feature names, comma separated", &self.features)?;
        let features = if names.is_empty() {
            vec![]
        } else {
            names.split(',').map(|s| s.trim().to_owned()).collect()
        };
        let classes = if task == Task::Multiclass {
            let n = self.classes.unwrap_or(3);
            Some(field("Number of classes", &n.to_string())?.parse()?)
        } else {
            self.classes
        };
        let group = if task == Task::Ranking {
            Some(field(
                "Query column",
                self.group.as_deref().unwrap_or("query"),
            )?)
        } else {
            self.group
        };
        let quantile = if task == Task::Quantile {
            Some(field("Quantile", &self.quantile.unwrap_or(0.9).to_string())?.parse()?)
        } else {
            self.quantile
        };
        let config = Config {
            version: FORMAT,
            data: Data { train, validation },
            schema: Schema {
                classes,
                group,
                quantile,
                categorical: self
                    .categorical
                    .into_iter()
                    .map(|v| v.trim().to_owned())
                    .collect(),
                ..Schema::new(task, target, features)
            },
            model: Default::default(),
            training: Default::default(),
        };
        config.write_new(&self.path)?;
        Ok(json!({"config":self.path,"task":task}))
    }
}
