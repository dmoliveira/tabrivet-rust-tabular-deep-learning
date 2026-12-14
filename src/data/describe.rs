//! One pass per file. Only training rows define the reference ranges,
//! category vocabulary, target distribution and optional correlations.
use super::{Config, Dataset, Moments, Record, Rows, Schema, Task, categories};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

mod heatmap;

/// Per-column diagnostics on raw values, before imputation or encoding.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Description {
    pub train: Dataset,
    /// Only features are required here. The digest covers the entire file.
    pub comparison: Dataset,
    pub target: TargetSummary,
    pub numeric: Vec<ColumnSummary>,
    pub categorical: Vec<CategorySummary>,
    pub correlations: Vec<Correlation>,
}

/// Training labels. Classification and ranking counts are indexed by
/// class ID or relevance grade, including zero counts. Other tasks use `numeric`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TargetSummary {
    pub name: String,
    pub task: Task,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub numeric: Option<NumericSummary>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub counts: Vec<u64>,
}

/// Observed values only. Empty columns have no mean, deviation or bounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct NumericSummary {
    pub observed: u64,
    pub missing: u64,
    pub zeros: u64,
    pub min: Option<f32>,
    pub max: Option<f32>,
    pub mean: Option<f64>,
    /// Population deviation; a constant column has deviation zero.
    pub std: Option<f64>,
}

/// Range counts exclude missing values and are undefined without a training range.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ColumnSummary {
    pub name: String,
    pub train: NumericSummary,
    pub comparison: NumericSummary,
    pub below_train_min: Option<u64>,
    pub above_train_max: Option<u64>,
    /// (Comparison mean − training mean) / training population deviation.
    /// Undefined if either mean is absent or the training input is constant.
    pub mean_shift_std: Option<f64>,
}

/// Counts for the same exact level in each file, before rare-level pooling.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CategoryCounts {
    pub value: String,
    pub train: u64,
    pub comparison: u64,
}

/// Counts are numbers of rows except for `train_levels`. Missing, rare
/// (seen but below `min_frequency`) and unseen are disjoint.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CategorySummary {
    pub name: String,
    pub train_levels: usize,
    pub min_frequency: u32,
    pub train_missing: u64,
    pub comparison_missing: u64,
    pub train_rare: u64,
    pub comparison_rare: u64,
    pub comparison_unseen: u64,
    /// Up to five levels by training frequency, breaking ties by UTF-8 order.
    pub top: Vec<CategoryCounts>,
}

/// Training-only Pearson correlation, using the rows observed for both columns.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Correlation {
    pub left: String,
    pub right: String,
    pub pairs: u64,
    /// Undefined for fewer than two pairs or a constant within those pairs.
    pub pearson: Option<f64>,
}

#[derive(Default, Clone)]
struct Stats {
    moments: Moments,
    min: f32,
    max: f32,
    zeros: u64,
}

impl Stats {
    fn add(&mut self, x: f32) {
        if x.is_nan() {
            return;
        }
        if self.moments.n == 0 {
            self.min = x;
            self.max = x;
        } else {
            self.min = self.min.min(x);
            self.max = self.max.max(x);
        }
        self.zeros += u64::from(x == 0.);
        self.moments.add(x);
    }

    fn summary(&self, rows: u64) -> NumericSummary {
        let observed = self.moments.n;
        NumericSummary {
            observed,
            missing: rows - observed,
            zeros: self.zeros,
            min: (observed > 0).then_some(self.min),
            max: (observed > 0).then_some(self.max),
            mean: (observed > 0).then_some(self.moments.mean),
            std: self.moments.population_std(),
        }
    }
}

#[derive(Default, Clone)]
struct Column {
    train: Stats,
    comparison: Stats,
    below: u64,
    above: u64,
}

impl Column {
    fn compare(&mut self, x: f32) {
        self.comparison.add(x);
        // NaN compares false on both sides. Discard counts for empty references.
        self.below += u64::from(x < self.train.min);
        self.above += u64::from(x > self.train.max);
    }

    fn summary(self, name: &str, n: u64, m: u64) -> ColumnSummary {
        let train = self.train.summary(n);
        let comparison = self.comparison.summary(m);
        let mean_shift_std = train
            .std
            .filter(|&s| s > 0.)
            .and_then(|s| Some((comparison.mean? - train.mean?) / s));
        ColumnSummary {
            name: name.to_owned(),
            train,
            comparison,
            below_train_min: train.min.map(|_| self.below),
            above_train_max: train.max.map(|_| self.above),
            mean_shift_std,
        }
    }
}

impl CategorySummary {
    // Keep the bounded training levels in lexical order until the very last row.
    fn compare(&mut self, value: &str) {
        if categories::missing(value) {
            self.comparison_missing += 1;
        } else if let Ok(i) = self.top.binary_search_by(|l| l.value.as_str().cmp(value)) {
            self.top[i].comparison += 1;
            self.comparison_rare += u64::from(self.top[i].train < u64::from(self.min_frequency));
        } else {
            self.comparison_unseen += 1;
        }
    }
}

#[derive(Default)]
struct Pair {
    i: usize,
    j: usize,
    x: Moments,
    y: Moments,
    cross: f64,
}

impl Pair {
    fn columns(schema: &Schema, names: &[&str]) -> Result<Vec<Self>> {
        ensure!(
            names.is_empty() || (2..=32).contains(&names.len()),
            "correlation needs 2..32 distinct numeric names"
        );
        let mut indices = Vec::new();
        let mut pairs = Vec::new();
        for &name in names {
            let j = if name == schema.target {
                ensure!(
                    !matches!(schema.task, Task::Multiclass | Task::Ranking),
                    "cannot correlate multiclass or ranking labels"
                );
                schema.features.len()
            } else {
                schema
                    .features
                    .iter()
                    .position(|n| n == name)
                    .with_context(|| format!("expected a numeric feature or target: {name}"))?
            };
            ensure!(
                !indices.contains(&j),
                "duplicate correlation column: {name}"
            );
            for &i in &indices {
                pairs.push(Self {
                    i,
                    j,
                    ..Self::default()
                });
            }
            indices.push(j);
        }
        Ok(pairs)
    }

    fn add(&mut self, row: &Record<'_>) {
        let value = |i: usize| row.values.get(i).copied().unwrap_or(row.label);
        let (x, y) = (value(self.i), value(self.j));
        if x.is_nan() || y.is_nan() {
            return;
        }
        // Online centered co-moment. Each pair has its own missingness mask.
        let dx = f64::from(x) - self.x.mean;
        self.x.add(x);
        self.y.add(y);
        self.cross += dx * (f64::from(y) - self.y.mean);
    }

    fn finish(self, schema: &Schema) -> Correlation {
        let name = |i: usize| schema.features.get(i).unwrap_or(&schema.target).clone();
        let pearson = (self.x.n > 1 && self.x.m2 > 0. && self.y.m2 > 0.)
            .then(|| (self.cross / (self.x.m2 * self.y.m2).sqrt()).clamp(-1., 1.));
        Correlation {
            left: name(self.i),
            right: name(self.j),
            pairs: self.x.n,
            pearson,
        }
    }
}

/// Compare validation inputs to training. Pass `&[]` for a linear scan or
/// 2–32 distinct names to also compute their training Pearson correlations.
/// Numeric features, numeric targets and binary targets are supported.
/// Use [`super::inspect`] separately for training and split checks.
///
/// ```
/// let config = tabrivet::Config::load("examples/mpg/regression.yaml".as_ref())?;
/// let report = tabrivet::data::describe(&config, &["weight", "mpg"])?;
/// assert_eq!(report.correlations[0].pairs, 280);
/// assert_eq!(report.numeric[5].above_train_max, Some(58)); // later model years
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn describe(config: &Config, correlate: &[&str]) -> Result<Description> {
    describe_csv(
        &config.schema,
        &config.data.train,
        &config.data.validation,
        correlate,
    )
}

/// Compare an arbitrary incoming CSV with a labeled training CSV. The second
/// file needs only feature columns, even for ranking. Extra columns are ignored.
/// Memory is bounded by the schema, training vocabulary and requested pairs;
/// unseen comparison categories are counted without storing their names.
pub fn describe_csv(
    schema: &Schema,
    train: &Path,
    comparison: &Path,
    correlate: &[&str],
) -> Result<Description> {
    schema.validate()?;
    let mut pairs = Pair::columns(schema, correlate)?;
    let mut columns = vec![Column::default(); schema.features.len()];
    let mut counts = categories::Counts::new(schema.categorical.len());
    let mut target = Stats::default();
    let mut labels = match schema.task {
        Task::Ranking => vec![0; 32],
        Task::Binary | Task::Multiclass => vec![0; schema.classes.unwrap_or(2)],
        _ => Vec::new(),
    };
    let mut rows = Rows::scan(train, schema).context("training header")?;
    while let Some(row) = rows.next().context("training CSV")? {
        for (c, &x) in columns.iter_mut().zip(row.values) {
            c.train.add(x);
        }
        counts.observe(row.categories())?;
        if labels.is_empty() {
            target.add(row.label);
        } else {
            labels[row.label as usize] += 1;
        }
        for pair in &mut pairs {
            pair.add(&row);
        }
    }
    ensure!(rows.count > 0, "empty training data");
    let train = rows.fingerprint()?;
    let min_frequency = schema.min_frequency.unwrap_or(1);
    let mut categorical = Vec::new();
    for (name, frequencies) in schema.categorical.iter().zip(counts.into_columns()) {
        let top = frequencies
            .into_iter()
            .map(|(value, train)| CategoryCounts {
                value,
                train,
                comparison: 0,
            })
            .collect::<Vec<_>>();
        categorical.push(CategorySummary {
            name: name.clone(),
            train_levels: top.len(),
            min_frequency,
            train_missing: train.rows - top.iter().map(|l| l.train).sum::<u64>(),
            train_rare: top
                .iter()
                .map(|l| l.train)
                .filter(|&n| n < u64::from(min_frequency))
                .sum(),
            comparison_missing: 0,
            comparison_rare: 0,
            comparison_unseen: 0,
            top,
        });
    }
    let mut rows =
        Rows::create(comparison, schema, false, true, None).context("comparison header")?;
    while let Some(row) = rows.next().context("comparison CSV")? {
        for (c, &x) in columns.iter_mut().zip(row.values) {
            c.compare(x);
        }
        for (c, value) in categorical.iter_mut().zip(row.categories()) {
            c.compare(value);
        }
    }
    ensure!(rows.count > 0, "empty comparison data");
    let comparison = rows.fingerprint()?;
    for column in &mut categorical {
        column.top.sort_by_key(|l| std::cmp::Reverse(l.train));
        column.top.truncate(5);
    }
    Ok(Description {
        numeric: columns
            .into_iter()
            .zip(&schema.features)
            .map(|(c, name)| c.summary(name, train.rows, comparison.rows))
            .collect(),
        categorical,
        target: TargetSummary {
            name: schema.target.clone(),
            task: schema.task,
            numeric: labels.is_empty().then(|| target.summary(train.rows)),
            counts: labels,
        },
        correlations: pairs.into_iter().map(|p| p.finish(schema)).collect(),
        train,
        comparison,
    })
}
