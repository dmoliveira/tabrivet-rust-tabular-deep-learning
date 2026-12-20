//! One envelope for predictions, recommendations and labeled CSV reports.
use super::{print_measured, report_cli::Diagnostics};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{path::PathBuf, time::Instant};
use tabrivet::{Ensemble, RankingReport, Task};

#[derive(clap::Args)]
pub(super) struct Options {
    /// Input CSV, with the target column when evaluating.
    #[arg(value_parser = crate::input_path())]
    input: PathBuf,
    /// Repeat once per distinct model, in the order to average.
    #[arg(long = "model", required = true, value_name = "FILE")]
    models: Vec<PathBuf>,
    /// Keep one model in memory at a time, reloading each for every batch.
    #[arg(long)]
    stream: bool,
    #[arg(long, default_value_t = 512)]
    batch_size: usize,
    /// Add classifier diagnostics or ranking metrics at k = 1, 3, 5 and 10.
    #[arg(long)]
    detailed: bool,
    #[command(flatten)]
    diagnostics: Diagnostics,
    /// With -o: classes per row. With --item: items per group (default 10).
    /// Without -o: ranking cutoffs to evaluate (e.g. 1,3,10).
    #[arg(long, value_delimiter = ',', conflicts_with = "Diagnostics")]
    top_k: Vec<usize>,
    /// Write a shortlist per group using this candidate ID column.
    #[arg(long, requires = "output")]
    item: Option<String>,
    /// Sorted group column for --item. Defaults to the fitted ranking query column.
    #[arg(long, requires = "item")]
    group: Option<String>,
    /// Write predictions or shortlists to this new CSV instead of evaluating.
    #[arg(long, short, conflicts_with_all = ["Diagnostics", "detailed"])]
    output: Option<PathBuf>,
}

#[derive(Serialize)]
struct Run<'a> {
    member_sha256: &'a [String],
    load_seconds: f64,
    stream: bool,
    batch_size: usize,
    threads: usize,
    #[serde(skip)]
    start: Instant,
    #[serde(skip)]
    begin: Instant,
}

impl Run<'_> {
    // Stream typed reports to stdout. Building a JSON tree for grouped
    // evaluation would make a second copy of every confusion matrix.
    fn print(self, rows: u64, result: impl Serialize) -> Result<()> {
        #[derive(Serialize)]
        struct Report<'a, T> {
            #[serde(flatten)]
            run: Run<'a>,
            rows: u64,
            #[serde(flatten)]
            result: T,
        }
        let start = self.start;
        print_measured(
            Report {
                run: self,
                rows,
                result,
            },
            start,
        )
    }

    fn evaluated(self, rows: u64, metrics: impl Serialize) -> Result<()> {
        #[derive(Serialize)]
        struct Evaluation<T> {
            metrics: T,
            evaluate_seconds: f64,
        }
        let evaluate_seconds = self.begin.elapsed().as_secs_f64();
        self.print(
            rows,
            Evaluation {
                metrics,
                evaluate_seconds,
            },
        )
    }
}

impl Options {
    pub(super) fn run(self) -> Result<()> {
        ensure!(
            self.output.is_none() || self.top_k.len() <= 1,
            "shortlist export requires a single --top-k"
        );
        let diagnostics = self.diagnostics.prepare()?;
        let start = Instant::now();
        #[cfg(feature = "torch")]
        tch::set_num_threads(1);
        let mean = if self.stream {
            Ensemble::stream(&self.models)?
        } else {
            Ensemble::load(&self.models)?
        };
        let size = self.batch_size;
        let run = Run {
            member_sha256: mean.member_sha256(),
            load_seconds: start.elapsed().as_secs_f64(),
            stream: self.stream,
            batch_size: size,
            threads: 1,
            start,
            begin: Instant::now(),
        };
        let schema = &mean.profile().schema;
        let input = &self.input;
        if let Some(path) = self.output {
            let rows = if let Some(item) = self.item {
                let group = self
                    .group
                    .as_deref()
                    .or(schema.group.as_deref())
                    .context("provide --group for a non-ranking model")?;
                let k = self.top_k.first().copied().unwrap_or(10);
                mean.recommend_csv(input, &path, size, group, &item, k)?
            } else if let Some(&k) = self.top_k.first() {
                ensure!(
                    schema.task.is_classification(),
                    "class shortlists require a classifier; use --item to export ranked items"
                );
                mean.top_classes_csv(input, &path, size, k)?
            } else {
                mean.predict_csv(input, &path, size)?
            };
            let predict_seconds = run.begin.elapsed().as_secs_f64();
            return run.print(
                rows,
                serde_json::json!({"output":path, "predict_seconds":predict_seconds}),
            );
        }

        ensure!(
            self.top_k.is_empty() || schema.task == Task::Ranking,
            "--top-k evaluation requires ranking. For a classifier use --detailed for top-k accuracy or add -o FILE to export classes"
        );
        let budgets = diagnostics.percentages();
        if let Some(group) = diagnostics.group_by.as_deref() {
            let report = mean.grouped_classification_report(input, group, size, budgets)?;
            diagnostics.save_grouped(&report)?;
            run.evaluated(report.overall.metrics.rows(), report)
        } else if diagnostics.requested() || self.detailed && schema.task != Task::Ranking {
            let report = mean.classification_report_with_review(input, size, budgets)?;
            diagnostics.save(&report)?;
            run.evaluated(report.metrics.rows(), report)
        } else if !self.top_k.is_empty() || self.detailed {
            let cutoffs = if self.top_k.is_empty() {
                RankingReport::DEFAULT_CUTOFFS
            } else {
                &self.top_k
            };
            let report = mean.ranking_report(input, size, cutoffs)?;
            run.evaluated(report.metrics.rows(), report)
        } else {
            let metrics = mean.evaluate(input, size)?;
            run.evaluated(metrics.rows(), metrics)
        }
    }
}
