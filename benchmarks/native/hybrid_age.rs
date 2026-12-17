//! One frozen text index and shared-buyer graph. Only the inputs to the
//! two products change. See benchmarks/hybrid-age-protocol.md.
mod buyer_design;
mod buyer_split;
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
use buyer_split::Buyers;
use clap::{Parser, Subcommand};
use design::*;
use purchase_trace::*;
use serde_json::{Value, json};
use std::path::PathBuf;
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
    buyers: Buyers<'a>,
    recent: Option<CsrMatrix>,
    full_affinity_bytes: usize,
}

impl<'a> Partition<'a> {
    fn new(past: &'a Snapshot<'_>, recent: Option<CsrMatrix>, cohort: Cohort) -> Result<Self> {
        let full_affinity_bytes = recent.as_ref().map_or(0, |a| a.summary().sparse_bytes);
        let buyers = Buyers::new(past, cohort)?;
        Ok(Self {
            recent: recent.map(|a| buyers.select(a)).transpose()?,
            buyers,
            full_affinity_bytes,
        })
    }

    fn query(&self, rule: Rule) -> Result<HybridQuery<&CsrMatrix>> {
        let q = HybridQuery::new(self.buyers.history.as_ref());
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
        let mut w = self.buyers.identity(text)?;
        w["graph_sha256"] = json!(checksum::digest(graph, None)?);
        w["decay_sha256"] = json!(
            self.recent
                .as_ref()
                .map(|a| checksum::digest(a, None))
                .transpose()?
        );
        w["full_affinity_bytes"] = json!(self.full_affinity_bytes);
        w["extra_bytes"] = json!(self.recent.as_ref().map_or(0, |a| a.summary().sparse_bytes));
        Ok(w)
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
