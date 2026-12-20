//! Generate an ordinary editable config. The guided form needs no TUI runtime.
use anyhow::{Result, ensure};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
};
use tabrivet::{Config, RankWeighting, Schema, TargetScaling, Task, data};

#[derive(Args)]
pub struct Init {
    /// New .yaml, .yml or .toml file. CSVs are relative to it or use @data/ with TABRIVET_DATA_ROOT.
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
    #[arg(long, conflicts_with = "infer")]
    features: Option<String>,
    /// Fit linear ramps at training quantiles, e.g. --piecewise-bins age=8. Repeat per number.
    #[arg(long, value_name = "COLUMN=COUNT")]
    piecewise_bins: Vec<String>,
    /// Infer input types from the training CSV. Review the suggested features.
    #[arg(long)]
    infer: bool,
    /// Comma-separated IDs, alternative targets or other columns to omit.
    #[arg(long, requires = "infer", value_delimiter = ',')]
    exclude: Vec<String>,
    /// Training-only loss weight column. Automatically excluded from inferred inputs.
    #[arg(long)]
    weight_column: Option<String>,
    /// Number of classes for a multiclass task.
    #[arg(long)]
    classes: Option<usize>,
    /// Comma-separated text or code features. Overrides numeric inference.
    #[arg(long, default_value = "")]
    categorical: String,
    /// Hash a categorical input before counting, e.g. --hash-buckets sku=256. Repeat per column.
    #[arg(long, value_name = "COLUMN=COUNT")]
    hash_buckets: Vec<String>,
    /// Pool levels or hash buckets below this observation count into one rare level.
    #[arg(long)]
    min_frequency: Option<u32>,
    /// Query column for ranking.
    #[arg(long)]
    group: Option<String>,
    /// Weight ranking pairs equally or by their effect on the first ten results.
    #[arg(long, value_enum, default_value_t)]
    rank_weighting: RankWeighting,
    /// Probability for a quantile model.
    #[arg(long)]
    quantile: Option<f64>,
    /// Regression label scaling, estimated on training rows only.
    #[arg(long, value_enum, default_value = "standard")]
    target_scaling: TargetScaling,
    /// Huber loss for regression: cutoff in the target's original units.
    #[arg(long, conflicts_with = "huber_delta")]
    huber_cutoff: Option<f64>,
    /// Huber loss for regression: threshold in fitted target-scale units.
    #[arg(long)]
    huber_delta: Option<f64>,
}

fn columns(value: &str) -> Vec<String> {
    if value.trim().is_empty() || value == "-" {
        vec![]
    } else {
        value.split(',').map(|s| s.trim().to_owned()).collect()
    }
}

fn column_count(spec: &str, option: &str) -> Result<(String, usize)> {
    let Some((name, count)) = spec.rsplit_once('=') else {
        anyhow::bail!("use --{option} COLUMN=COUNT");
    };
    Ok((name.trim().to_owned(), count.trim().parse()?))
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
            "Task (regression, poisson, quantile, binary, multiclass, ranking)",
            self.task.to_possible_value().unwrap().get_name(),
        )?;
        let task = Task::from_str(&task, true).map_err(anyhow::Error::msg)?;
        let train = field("Training CSV", &self.train)?;
        let validation = field("Validation CSV", &self.validation)?;
        let target = field("Target column", &self.target)?;
        let features = if self.infer {
            vec![]
        } else {
            let default = if self.categorical.is_empty()
                && self.hash_buckets.is_empty()
                && self.piecewise_bins.is_empty()
            {
                "feature_a,feature_b"
            } else {
                ""
            };
            columns(&field(
                "Numeric columns, comma separated (- for none)",
                self.features.as_deref().unwrap_or(default),
            )?)
        };
        let categorical = columns(&field(
            "Categorical columns, comma separated (- for none)",
            &self.categorical,
        )?);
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
        let mut schema = Schema {
            classes,
            group,
            quantile,
            target_scaling: self.target_scaling,
            categorical,
            min_frequency: self.min_frequency,
            ..Schema::new(task, target, features)
        };
        for spec in self.piecewise_bins {
            let (name, count) = column_count(&spec, "piecewise-bins")?;
            ensure!(
                schema.piecewise_bins.insert(name.clone(), count).is_none(),
                "duplicate piecewise_bins column: {name}"
            );
            if !self.infer && !schema.features.contains(&name) {
                schema.features.push(name);
            }
        }
        for spec in self.hash_buckets {
            let (name, count) = column_count(&spec, "hash-buckets")?;
            ensure!(
                schema.hash_buckets.insert(name.clone(), count).is_none(),
                "duplicate hash_buckets column: {name}"
            );
            if !schema.categorical.contains(&name) {
                schema.categorical.push(name);
            }
        }
        if self.infer {
            let base = self
                .path
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."));
            let mut exclude: Vec<_> = self.exclude.iter().map(|s| s.trim().to_owned()).collect();
            if let Some(name) = &self.weight_column
                && !exclude.contains(name)
            {
                exclude.push(name.clone());
            }
            let input = tabrivet::config::dataset_path(&train)?;
            data::infer_features(&base.join(input), &mut schema, &exclude)?;
            eprintln!("Review inputs for IDs and other labels before training.");
        }
        let mut config = Config::new(schema, train, validation);
        config.training.rank_weighting = self.rank_weighting;
        config.training.weight_column = self.weight_column;
        config.training.huber_cutoff = self.huber_cutoff;
        config.training.huber_delta = self.huber_delta;
        config.write_new(&self.path)?;
        Ok(json!({"config":self.path,"task":task,"schema":config.schema}))
    }
}
