//! Classifier diagnostics, model-free prediction evaluation and log replay.
use super::{chart_output, print_measured};
use anyhow::{Context, Result, ensure};
use clap::Args;
use std::path::PathBuf;
use tabrivet::{
    ClassificationReport, FoldExport, GroupedClassificationReport, Metrics, PredictionColumns,
    PredictionCsv, PredictionCsvReport, RankingCsv, RankingCsvReport, RankingReport, ReviewReport,
    StoppingGrid,
};

#[derive(Args)]
pub(super) struct PreviewStopping {
    /// Idle run directory with config.toml and metrics.jsonl.
    run: PathBuf,
    /// Comma-separated absolute margins, e.g. 0,0.01. Defaults to the saved margin.
    #[arg(long, value_delimiter = ',')]
    min_delta: Vec<f64>,
    /// Comma-separated waits in epochs. Zero disables stopping. Defaults to the saved wait.
    #[arg(long, value_delimiter = ',')]
    patience: Vec<u32>,
    /// Total epoch limit. Defaults to the last recorded limit, including resumes.
    #[arg(long)]
    epochs: Option<u32>,
}

impl PreviewStopping {
    pub(super) fn run(self) -> Result<()> {
        let start = std::time::Instant::now();
        let grid = StoppingGrid {
            min_delta: &self.min_delta,
            patience: &self.patience,
            epochs: self.epochs,
        };
        print_measured(grid.preview(self.run)?, start)
    }
}

#[derive(Args)]
pub(super) struct ScoreRanking {
    /// Labeled candidates in ascending UTF-8 query ID order.
    #[arg(value_parser = crate::input_path())]
    input: PathBuf,
    /// Query ID column.
    #[arg(long, value_name = "COLUMN")]
    group: String,
    /// Integer relevance column (0..31). Any positive grade is a match.
    #[arg(long, value_name = "COLUMN")]
    target: String,
    /// Higher-is-better score column. Equal scores preserve input order.
    #[arg(long, value_name = "COLUMN", default_value = "score")]
    score: String,
    /// Read scores from this CSV in the same row order instead of INPUT.
    #[arg(long, value_name = "FILE", value_parser = crate::input_path())]
    scores: Option<PathBuf>,
    /// Check exact candidate IDs in both files. Otherwise rows pair by position alone.
    #[arg(long, requires = "scores", value_name = "COLUMN")]
    row_id: Option<String>,
    /// Up to 64 distinct list lengths, e.g. 1,5,20 (default: 1,3,5,10).
    #[arg(long, value_delimiter = ',')]
    top_k: Vec<usize>,
}

fn cutoffs(requested: &[usize]) -> &[usize] {
    if requested.is_empty() {
        RankingReport::DEFAULT_CUTOFFS
    } else {
        requested
    }
}

impl ScoreRanking {
    pub(super) fn run(self) -> Result<()> {
        let csv = RankingCsv {
            group: &self.group,
            target: &self.target,
            score: &self.score,
            scores: self.scores.as_deref(),
            row_id: self.row_id.as_deref(),
        };
        let start = std::time::Instant::now();
        print_measured(csv.report(&self.input, cutoffs(&self.top_k))?, start)
    }
}

#[derive(Args)]
#[command(group(clap::ArgGroup::new("predictions")
    .args(["prediction", "classes", "probabilities"]).required(true)))]
pub(super) struct ScorePredictions {
    /// Labeled CSV, optionally including the predictions.
    #[arg(value_parser = crate::input_path())]
    input: PathBuf,
    /// Actual value or zero-based class ID.
    #[arg(long, value_name = "COLUMN")]
    target: String,
    /// Scalar prediction in original units (regression unless --poisson or --quantile).
    #[arg(long, value_name = "COLUMN")]
    prediction: Option<String>,
    /// Interpret --prediction as a positive Poisson rate.
    #[arg(long, requires = "prediction", conflicts_with_all = ["quantile", "classes", "probabilities"])]
    poisson: bool,
    /// Interpret --prediction as this quantile (0 < Q < 1).
    #[arg(long, requires = "prediction", value_name = "Q", conflicts_with_all = ["classes", "probabilities"])]
    quantile: Option<f64>,
    /// Read probability_0 through probability_{N-1}, e.g. --classes 2.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u16).range(2..=256))]
    classes: Option<u16>,
    /// Custom probability columns in class-ID order (e.g. no,yes).
    #[arg(long, value_delimiter = ',', value_name = "COLUMNS")]
    probabilities: Vec<String>,
    /// Row weights in INPUT: zero or [1e-6, 1e6]. Defaults to unit weights.
    #[arg(long, value_name = "COLUMN")]
    weight_column: Option<String>,
    /// Give each distinct group in INPUT one vote. Reads INPUT twice.
    #[arg(long, value_name = "COLUMN", conflicts_with = "weight_column")]
    equal_groups: Option<String>,
    /// Separate prediction CSV in exactly the same order as INPUT.
    #[arg(long, value_name = "FILE", value_parser = crate::input_path())]
    scores: Option<PathBuf>,
    /// Check exact IDs in both files. Otherwise rows pair by position alone.
    #[arg(long, requires = "scores", value_name = "COLUMN")]
    row_id: Option<String>,
}

impl ScorePredictions {
    pub(super) fn run(self) -> Result<()> {
        let names = match self.classes {
            Some(n) => (0..n).map(|i| format!("probability_{i}")).collect(),
            None => self.probabilities,
        };
        let cols: Vec<_> = names.iter().map(String::as_str).collect();
        let prediction = match self.prediction.as_deref() {
            None => PredictionColumns::Probabilities(&cols),
            Some(column) if self.poisson => PredictionColumns::Poisson(column),
            Some(column) => match self.quantile {
                Some(quantile) => PredictionColumns::Quantile { column, quantile },
                None => PredictionColumns::Regression(column),
            },
        };
        let csv = PredictionCsv {
            target: &self.target,
            prediction,
            weight_column: self.weight_column.as_deref(),
            scores: self.scores.as_deref(),
            row_id: self.row_id.as_deref(),
        };
        let start = std::time::Instant::now();
        match self.equal_groups {
            Some(group) => print_measured(csv.report_equal_groups(&self.input, &group)?, start),
            None => print_measured(csv.report(&self.input)?, start),
        }
    }
}

#[derive(Args)]
pub(super) struct ScoreFolds {
    /// Completed run containing report.json and out-of-fold.csv.
    run: PathBuf,
    /// Original data.train CSV, including the history before a backtest.
    #[arg(value_parser = crate::input_path())]
    input: PathBuf,
    /// Original target column. The report supplies the objective.
    #[arg(long, value_name = "COLUMN")]
    target: String,
    /// Evaluation weights on scored rows only (non-ranking); defaults to one.
    #[arg(long, value_name = "COLUMN")]
    weight_column: Option<String>,
    /// Ranking only: 1–64 distinct list sizes (default: 1,3,5,10).
    #[arg(long, value_delimiter = ',', conflicts_with = "weight_column")]
    top_k: Vec<usize>,
}

impl ScoreFolds {
    pub(super) fn run(self) -> Result<()> {
        #[derive(serde::Serialize)]
        #[serde(untagged)]
        enum Scores {
            Ranking(RankingCsvReport),
            Predictions(PredictionCsvReport),
        }
        #[derive(serde::Serialize)]
        struct Summary {
            target: String,
            first_source_row: u64,
            last_source_row: u64,
            folds: usize,
            #[serde(flatten)]
            scores: Scores,
        }

        let start = std::time::Instant::now();
        let run = FoldExport::open(self.run)?;
        let scores = if matches!(run.pooled(), Metrics::Ranking { .. }) {
            ensure!(
                self.weight_column.is_none(),
                "ranking already gives each eligible query one vote"
            );
            Scores::Ranking(run.score_ranking(self.input, &self.target, cutoffs(&self.top_k))?)
        } else {
            ensure!(self.top_k.is_empty(), "--top-k requires ranking");
            Scores::Predictions(run.score_predictions(
                self.input,
                &self.target,
                self.weight_column.as_deref(),
            )?)
        };
        print_measured(
            Summary {
                target: self.target,
                first_source_row: run.first_source_row(),
                last_source_row: run.source().rows,
                folds: run.folds(),
                scores,
            },
            start,
        )
    }
}

#[derive(Args)]
#[group(multiple = true)]
pub(super) struct Diagnostics {
    /// Report overall and by a CSV column. Review and reliability charts use the overall scores.
    #[arg(long, value_name = "COLUMN")]
    pub group_by: Option<String>,
    /// Plot log loss and accuracy by group in a new SVG.
    #[arg(long, value_name = "FILE.svg", requires = "group_by", conflicts_with_all = ["reliability", "review_chart"])]
    group_chart: Option<PathBuf>,
    /// Plot classifier confidence vs accuracy in a new SVG.
    #[arg(long, value_name = "FILE.svg", conflicts_with = "review_chart")]
    reliability: Option<PathBuf>,
    /// Binary only: review the top percentages by class-1 score (e.g. 1,5,10).
    #[arg(long, value_delimiter = ',', value_parser = clap::value_parser!(u8).range(1..=100))]
    review_percent: Vec<u8>,
    /// Plot precision and recall in a new SVG. Defaults to 1,5,10,20,50,100 percent.
    #[arg(long, value_name = "FILE.svg")]
    review_chart: Option<PathBuf>,
}

impl Diagnostics {
    /// Check the output destination before a potentially large CSV scan.
    pub fn prepare(mut self) -> Result<Self> {
        self.group_chart = self.group_chart.as_deref().map(chart_output).transpose()?;
        self.reliability = self.reliability.as_deref().map(chart_output).transpose()?;
        self.review_chart = self.review_chart.as_deref().map(chart_output).transpose()?;
        if self.review_chart.is_some() && self.review_percent.is_empty() {
            self.review_percent
                .extend_from_slice(ReviewReport::DEFAULT_PERCENTAGES);
        }
        Ok(self)
    }

    pub fn requested(&self) -> bool {
        self.group_by.is_some() || self.reliability.is_some() || !self.review_percent.is_empty()
    }

    pub fn percentages(&self) -> &[u8] {
        &self.review_percent
    }

    pub fn save_grouped(&self, report: &GroupedClassificationReport) -> Result<()> {
        if let Some(path) = &self.group_chart {
            report.save_loss(path)
        } else {
            self.save(&report.overall)
        }
    }

    pub fn save(&self, report: &ClassificationReport) -> Result<()> {
        if let Some(path) = &self.reliability {
            report.save_reliability(path)?;
        }
        if let Some(path) = &self.review_chart {
            report
                .review
                .as_ref()
                .context("missing review budgets")?
                .save_svg(path)?;
        }
        Ok(())
    }
}
