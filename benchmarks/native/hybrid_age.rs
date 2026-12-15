//! One frozen text index and shared-buyer graph. Only the inputs to the
//! two products change. See benchmarks/hybrid-age-protocol.md.
#[path = "../../examples/retail/checksum.rs"]
mod checksum;
#[path = "hybrid_age/design.rs"]
mod design;
mod purchase_quality;
mod purchase_trace;
#[path = "hybrid_age/quality.rs"]
mod quality;
#[path = "../../examples/retail/mod.rs"]
mod retail;
#[path = "hybrid_age/timing.rs"]
mod timing;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use design::*;
use purchase_trace::*;
use serde_json::{Value, json};
use std::{borrow::Cow, path::PathBuf};
use tabrivet::{
    baskets::{PurchaseLog, Snapshot},
    features::Tfidf,
    matrix::{CsrMatrix, HybridIndex, HybridQuery},
};

#[derive(Parser)]
struct Args {
    /// Prepared Online Retail catalog and purchase days.
    data: PathBuf,
    cohort: Cohort,
    #[command(subcommand)]
    stage: Stage,
}

#[derive(Subcommand)]
enum Stage {
    /// Run all three earlier two-month windows.
    Rehearse,
    /// Record ordered lists for the locked October–November comparison.
    Holdout { output: PathBuf },
    /// Measure one rule without any label construction.
    Time {
        rule: Rule,
        #[arg(long)]
        calls: bool,
    },
}

struct Partition<'a> {
    reference: Cow<'a, CsrMatrix>,
    history: Cow<'a, CsrMatrix>,
    recent: Option<CsrMatrix>,
    // Query row -> snapshot row, including shoppers with no future orders.
    rows: Vec<usize>,
    full_affinity_bytes: usize,
}

impl<'a> Partition<'a> {
    fn new(past: &'a Snapshot<'_>, recent: Option<CsrMatrix>, cohort: Cohort) -> Result<Self> {
        let full_affinity_bytes = recent.as_ref().map_or(0, |a| a.summary().sparse_bytes);
        let h = past.history();
        let rows = 0..past.shoppers().len();
        if cohort == Cohort::All {
            return Ok(Self {
                reference: Cow::Borrowed(h),
                history: Cow::Borrowed(h),
                recent,
                rows: rows.collect(),
                full_affinity_bytes,
            });
        }
        let (base, rows): (Vec<_>, Vec<_>) = rows.partition(|&i| past.shoppers()[i] % 2 == 0);
        Ok(Self {
            reference: Cow::Owned(h.select_rows(&base, BUDGET)?),
            history: Cow::Owned(h.select_rows(&rows, BUDGET)?),
            recent: recent.map(|a| a.select_rows(&rows, BUDGET)).transpose()?,
            rows,
            full_affinity_bytes,
        })
    }

    fn query(&self, rule: Rule) -> Result<HybridQuery<&CsrMatrix>> {
        let q = HybridQuery::new(self.history.as_ref());
        let recent = || self.recent.as_ref().context("missing affinity");
        Ok(match rule {
            Rule::Count => q,
            Rule::Text => q.with_content(recent()?),
            Rule::Buyers => q.with_behavior(recent()?),
            Rule::Both => q.with_content(recent()?).with_behavior(recent()?),
        })
    }

    // Compute before transferring ownership of the graph to HybridIndex.
    fn identity(&self, text: &CsrMatrix, graph: &CsrMatrix) -> Result<Value> {
        Ok(json!({
            "text_sha256":checksum::digest(text,None)?,
            "graph_sha256":checksum::digest(graph,None)?,
            "reference_sha256":checksum::digest(&self.reference,None)?,
            "history_sha256":checksum::digest(&self.history,None)?,
            "decay_sha256":self.recent.as_ref().map(|a| checksum::digest(a,None)).transpose()?,
            "full_affinity_bytes":self.full_affinity_bytes,
            "extra_bytes":self.recent.as_ref().map_or(0, |a| a.summary().sparse_bytes),
        }))
    }
}

fn main() -> Result<()> {
    let Args {
        data,
        cohort,
        stage,
    } = Args::parse();
    let end = match stage {
        Stage::Rehearse | Stage::Time { .. } => FINAL,
        Stage::Holdout { .. } => FINAL + HORIZON,
    };
    let retail::Retail { names, mut events } = retail::load(&data)?;
    events.retain(|e| e.0 < end);
    let text = Tfidf::fit(&names, TERMS)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let result = match stage {
        Stage::Rehearse => Value::Array(
            WINDOWS
                .into_iter()
                .map(|day| quality::score(&log, &text, cohort, day, None))
                .collect::<Result<_>>()?,
        ),
        Stage::Holdout { output } => quality::score(&log, &text, cohort, FINAL, Some(&output))?,
        Stage::Time { rule, calls } => timing::run(&log, text, cohort, rule, calls)?,
    };
    serde_json::to_writer(std::io::stdout().lock(), &result)?;
    Ok(())
}
