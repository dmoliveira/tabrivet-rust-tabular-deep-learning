//! Shared classifier diagnostics for tabular and text evaluation.
use super::chart_output;
use anyhow::{Context, Result};
use clap::Args;
use std::path::PathBuf;
use tabrivet::{ClassificationReport, GroupedClassificationReport, ReviewReport};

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
