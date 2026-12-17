//! One resident score matrix per process. Only `evaluate` and consuming
//! the returned report belong inside either measurement.
#[path = "../../../examples/retail/checksum.rs"]
mod checksum;
#[path = "../../../examples/retail/counts.rs"]
mod counts;

use anyhow::{Result, bail, ensure};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::{Value, json};
use std::{env, hint::black_box, path::PathBuf};
use tabrivet::{
    baskets::PurchaseWindow,
    features::Bm25Params,
    matrix::CsrMatrix,
    ranking::{DiscoveryReport, RankingReport, report_discovery, report_shortlists},
};

pub const CUTS: &[usize] = RankingReport::DEFAULT_CUTOFFS;
const BUDGET: usize = 64 << 20;

#[derive(ValueEnum, Serialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Pool {
    Ten,
    Full,
}

#[derive(ValueEnum, Serialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Ranking,
    Discovery,
}

#[derive(ValueEnum, Clone, Copy)]
enum Mode {
    Lists,
    Csr,
}

#[derive(clap::Args)]
pub struct Input {
    data: PathBuf,
    #[arg(value_enum)]
    pool: Pool,
    #[arg(value_enum)]
    kind: Kind,
    #[arg(value_enum)]
    mode: Mode,
}

pub struct Request {
    input: Input,
    pub window: PurchaseWindow,
    graph: CsrMatrix,
    pub scores: CsrMatrix,
}

#[derive(PartialEq, Serialize)]
#[serde(untagged)]
pub enum Answer {
    Ranking(RankingReport),
    Discovery(DiscoveryReport),
}

impl Answer {
    pub fn consume(&self) -> u64 {
        match black_box(self) {
            Self::Ranking(r) => r.metrics.rows(),
            Self::Discovery(d) => d.recommendations.ranking.metrics.rows(),
        }
    }
}

impl Input {
    pub fn load(self) -> Result<Request> {
        ensure!(
            size_of::<usize>() == 8 && env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"),
            "use a 64-bit host with RAYON_NUM_THREADS=1"
        );
        let items = counts::names(&self.data)?.len();
        let events = match items {
            128 => 79_150,
            2877 => 302_614,
            _ => bail!("unknown retail catalog"),
        };
        let window = counts::load(&self.data, items, Some(events))?.window(304..365, BUDGET)?;
        let h = &window.history;
        let graph = h.bm25_neighbors(10, Bm25Params::default(), BUDGET)?;
        let scores = match self.pool {
            Pool::Ten => h.mul_sparse_top_k(&graph, 10, BUDGET)?,
            Pool::Full => h.mul_sparse(&graph, BUDGET)?,
        };
        Ok(Request {
            input: self,
            window,
            graph,
            scores,
        })
    }
}

impl Request {
    pub fn method(&self) -> &'static str {
        match self.input.mode {
            Mode::Lists => "lists",
            Mode::Csr => "csr",
        }
    }

    pub fn evaluate(&self) -> Result<Answer> {
        let (h, labels) = (&self.window.history, &self.window.labels);
        let scores = &self.scores;
        Ok(match self.input.kind {
            Kind::Ranking => Answer::Ranking(match self.input.mode {
                Mode::Lists => report_shortlists(labels, scores.ranked_columns(), CUTS)?,
                Mode::Csr => scores.report_shortlists(labels, CUTS)?,
            }),
            Kind::Discovery => Answer::Discovery(match self.input.mode {
                Mode::Lists => report_discovery(h, labels, scores.ranked_columns(), CUTS)?,
                Mode::Csr => scores.report_discovery(h, labels, CUTS)?,
            }),
        })
    }

    // The supervisor compares the complete first report and all three
    // digests with the calibrated probe for this specific side.
    pub fn output(&self, answer: &Answer) -> Result<Value> {
        let w = &self.window;
        let stats = self.scores.summary();
        ensure!(answer.consume() == stats.nonzero as u64, "lost score rows");
        Ok(json!({
            "products":stats.columns, "pool":self.input.pool,"kind":self.input.kind,
            "method":self.method(), "score_bytes":stats.sparse_bytes,
            "window_sha256":checksum::digest(&w.history, Some((&w.shoppers, &w.labels)))?,
            "graph_sha256":checksum::digest(&self.graph, None)?,
            "scores_sha256":checksum::digest(&self.scores, None)?,
            "report":answer,
        }))
    }
}
