//! One pass per file. Only training rows define the reference ranges,
//! category vocabulary, target distribution and optional correlations.
use super::{Config, Dataset, Moments, Record, Rows, Schema, Task, categories};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

mod chart;
mod heatmap;
mod pairs;
pub use pairs::{CategoryPair, PairShift};
mod shift;
use shift::CategoryColumn;
pub use shift::{CategoryBucket, CategoryChange, CategoryShift};

/// Row and column diagnostics on raw inputs, including the effect of pooling
/// rare categories. Training rows define every reference statistic.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Description {
    pub train: Dataset,
    /// Only features are required here. The digest covers the entire file.
    pub comparison: Dataset,
    /// Comparison rows counted once per condition, even if several features match.
    pub row_shift: RowShift,
    pub target: TargetSummary,
    pub numeric: Vec<ColumnSummary>,
    pub categorical: Vec<CategorySummary>,
    pub correlations: Vec<Correlation>,
    /// Joint support before rare-level pooling, when requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair_shift: Option<PairShift>,
}

/// Counts of comparison rows, before normalization or category pooling.
///
/// A row can contribute to multiple counts. Use `novel_input` instead of
/// adding the per-condition counts. This checks individual feature values,
/// not new combinations of previously observed values.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RowShift {
    /// At least one observed number strictly below or above its training range.
    pub outside_numeric_range: u64,
    /// An observed number in a column with no observed training numbers.
    pub no_numeric_reference: u64,
    /// At least one nonmissing level absent from training. For hashed
    /// columns this detects new buckets, not new strings. Rare levels are known.
    pub unseen_category: u64,
    /// Union of the preceding three conditions. Missing values alone do not qualify.
    pub novel_input: u64,
    /// At least one missing input, numeric or categorical.
    pub missing_input: u64,
}

enum Observation {
    Known,
    Missing,
    Outside,
    NoReference,
    Unseen,
}

impl RowShift {
    fn add(&mut self, cells: impl Iterator<Item = Observation>) {
        let (mut outside, mut no_ref, mut unseen, mut missing) = (false, false, false, false);
        for cell in cells {
            match cell {
                Observation::Known => {}
                Observation::Missing => missing = true,
                Observation::Outside => outside = true,
                Observation::NoReference => no_ref = true,
                Observation::Unseen => unseen = true,
            }
        }
        self.outside_numeric_range += u64::from(outside);
        self.no_numeric_reference += u64::from(no_ref);
        self.unseen_category += u64::from(unseen);
        self.novel_input += u64::from(outside || no_ref || unseen);
        self.missing_input += u64::from(missing);
    }
}

/// Labels in one split. Classification and ranking counts are indexed by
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

/// Counts before pooling. On hashed columns, `value` is a zero-based
/// bucket label such as `b0042`, not the source string.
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
    /// For hashed inputs all level counts and shifts describe buckets,
    /// including `train_levels` (occupied buckets) and `comparison_unseen`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hash_buckets: Option<usize>,
    pub train_levels: usize,
    pub min_frequency: u32,
    pub train_missing: u64,
    pub comparison_missing: u64,
    pub train_rare: u64,
    pub comparison_rare: u64,
    pub comparison_unseen: u64,
    /// Distribution changes over the whole column, including levels absent from `top`.
    pub shift: CategoryShift,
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

pub(super) struct TargetStats {
    numbers: Stats,
    counts: Vec<u64>,
}

impl TargetStats {
    pub(super) fn new(schema: &Schema) -> Self {
        let counts = match schema.task {
            Task::Ranking => vec![0; 32],
            Task::Binary | Task::Multiclass => vec![0; schema.classes.unwrap_or(2)],
            _ => Vec::new(),
        };
        Self {
            numbers: Stats::default(),
            counts,
        }
    }

    pub(super) fn add(&mut self, label: f32) {
        if self.counts.is_empty() {
            self.numbers.add(label);
        } else {
            self.counts[label as usize] += 1;
        }
    }

    pub(super) fn finish(self, schema: &Schema, rows: u64) -> TargetSummary {
        TargetSummary {
            name: schema.target.clone(),
            task: schema.task,
            numeric: self.counts.is_empty().then(|| self.numbers.summary(rows)),
            counts: self.counts,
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
    fn compare(&mut self, x: f32) -> Observation {
        if x.is_nan() {
            return Observation::Missing;
        }
        self.comparison.add(x);
        if self.train.moments.n == 0 {
            return Observation::NoReference;
        }
        if x < self.train.min {
            self.below += 1;
        } else if x > self.train.max {
            self.above += 1;
        } else {
            return Observation::Known;
        }
        Observation::Outside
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
/// assert_eq!(report.row_shift.outside_numeric_range, 58);
/// assert_eq!(report.row_shift.missing_input, 2); // also among those 58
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
/// file needs only feature columns, even for ranking. Extra columns count
/// toward the CSV limits and file digest but do not affect the statistics.
/// Memory is bounded by the schema, training vocabulary and requested pairs;
/// unseen comparison categories are counted without storing their names.
///
/// ```
/// use tabrivet::{Config, data};
/// let c = Config::load("examples/bank/classifier.yaml".as_ref())?;
/// // Pass another path in place of `validation` to check a new batch.
/// let scan = data::describe_csv(&c.schema, &c.data.train, &c.data.validation, &[])?;
/// assert_eq!((scan.train.rows, scan.comparison.rows), (24_712, 8_238));
/// assert_eq!((scan.numeric.len(), scan.categorical.len()), (3, 8));
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn describe_csv(
    schema: &Schema,
    train: &Path,
    comparison: &Path,
    correlate: &[&str],
) -> Result<Description> {
    describe_csv_with_pairs(schema, train, comparison, correlate, &[])
}

/// As [`describe_csv`], with up to 64 distinct pairs of categorical inputs.
/// Uses training-only codes before pooling and bucket IDs for hashed inputs.
/// At most 262,144 distinct tuples across all requested pairs.
pub fn describe_csv_with_pairs(
    schema: &Schema,
    train: &Path,
    comparison: &Path,
    correlate: &[&str],
    categorical_pairs: &[(&str, &str)],
) -> Result<Description> {
    schema.validate()?;
    let mut joint = pairs::Index::new(schema, categorical_pairs)?;
    let mut pairs = Pair::columns(schema, correlate)?;
    let mut columns = vec![Column::default(); schema.features.len()];
    let mut counts = categories::Counts::new(schema);
    let mut target = TargetStats::new(schema);
    let mut rows = Rows::scan(train, schema).context("training header")?;
    while let Some(row) = rows.next().context("training CSV")? {
        for (c, &x) in columns.iter_mut().zip(row.values) {
            c.train.add(x);
        }
        counts.observe(row.categories())?;
        if let Some(index) = &mut joint {
            index.observe(&row, true)?;
        }
        target.add(row.label);
        for pair in &mut pairs {
            pair.add(&row);
        }
    }
    ensure!(rows.count > 0, "empty training data");
    let train = rows.fingerprint()?;
    let min_frequency = schema.min_frequency.unwrap_or(1);
    let mut categorical = counts
        .into_columns()
        .into_iter()
        .map(CategoryColumn::from_counts)
        .collect::<Vec<_>>();
    let mut rows =
        Rows::create(comparison, schema, false, true, None).context("comparison header")?;
    let mut row_shift = RowShift::default();
    while let Some(row) = rows.next().context("comparison CSV")? {
        if let Some(index) = &mut joint {
            index.observe(&row, false)?;
        }
        let numbers = columns
            .iter_mut()
            .zip(row.values)
            .map(|(c, &x)| c.compare(x));
        let levels = categorical
            .iter_mut()
            .zip(row.categories())
            .map(|(c, s)| c.compare(s));
        row_shift.add(numbers.chain(levels));
    }
    ensure!(rows.count > 0, "empty comparison data");
    let comparison = rows.fingerprint()?;
    Ok(Description {
        numeric: columns
            .into_iter()
            .zip(&schema.features)
            .map(|(c, name)| c.summary(name, train.rows, comparison.rows))
            .collect(),
        categorical: categorical
            .into_iter()
            .zip(&schema.categorical)
            .map(|(c, name)| c.finish(name, min_frequency, train.rows, comparison.rows))
            .collect(),
        target: target.finish(schema, train.rows),
        correlations: pairs.into_iter().map(|p| p.finish(schema)).collect(),
        pair_shift: joint.map(pairs::Index::finish),
        train,
        comparison,
        row_shift,
    })
}
