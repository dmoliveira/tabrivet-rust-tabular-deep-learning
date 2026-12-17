//! Identical log, requested IDs and count verification for clocks and probes.
#[path = "../../../examples/retail/mod.rs"]
mod retail;
#[path = "rows.rs"]
mod rows;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use rows::{BUDGET, Query, record};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{hint::black_box, path::PathBuf};
use tabrivet::{
    baskets::PurchaseLog,
    features::Tfidf,
    matrix::{CsrBuilder, CsrMatrix},
};

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Snapshot,
    Direct,
}

#[derive(clap::Args)]
pub struct Input {
    data: PathBuf,
    cutoff: u32,
    #[arg(value_enum)]
    query: Query,
    #[arg(value_enum)]
    mode: Mode,
}

pub struct Request {
    input: Input,
    log: PurchaseLog,
    ids: Vec<u64>,
    products: usize,
}

pub struct Answer {
    pub counts: CsrMatrix,
    // Only Snapshot All returns an ID vector. Check it on the first
    // request, then just drop it with the counts on every timed call.
    order: Option<Vec<u64>>,
}

impl Answer {
    pub fn cells(&self) -> usize {
        black_box(&self.counts).csr_parts().1.len()
    }
}

impl Input {
    pub fn load(self) -> Result<Request> {
        let retail::Retail { names, events } = retail::load(&self.data)?;
        let ids = self.query.ids(&events, self.cutoff);
        let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
        Ok(Request {
            input: self,
            log: PurchaseLog::from_sparse(text, events)?,
            ids,
            products: names.len(),
        })
    }
}

impl Request {
    pub fn lookup(&self) -> Result<Answer> {
        let cutoff = self.input.cutoff;
        if let Mode::Direct = self.input.mode {
            return Ok(Answer {
                counts: self.log.history_for(cutoff, &self.ids, BUDGET)?,
                order: None,
            });
        }
        let past = self.log.before(cutoff)?;
        let counts = match self.input.query {
            Query::Single => {
                let i = past
                    .shoppers()
                    .binary_search(&self.ids[0])
                    .ok()
                    .context("missing shopper")?;
                past.history().select_rows(&[i], BUDGET)?
            }
            Query::Mixed => {
                let mut rows = CsrBuilder::new(self.products, BUDGET)?;
                for id in &self.ids {
                    let row = match past.shoppers().binary_search(id) {
                        Ok(i) => past.history().row(i)?,
                        Err(_) => &[],
                    };
                    rows.push_row(row.iter().map(|&(i, count)| (i as usize, count)))?;
                }
                rows.finish()?
            }
            Query::All => {
                let (ids, counts) = past.into_history();
                return Ok(Answer {
                    counts,
                    order: Some(ids),
                });
            }
        };
        Ok(Answer {
            counts,
            order: None,
        })
    }

    /// The supervisor checks this entire record against the independent CSV counts.
    pub fn verify(&self, answer: &Answer) -> Result<Value> {
        if let Some(order) = &answer.order {
            ensure!(order == &self.ids, "snapshot order changed");
        }
        let counts = &answer.counts;
        ensure!(counts.shape() == (self.ids.len(), self.products));
        let summary = counts.summary();
        ensure!(summary.sparse_bytes <= BUDGET);
        let mut hash = Sha256::new();
        let mut empty = 0;
        for (i, id) in self.ids.iter().enumerate() {
            let row = counts.row(i)?;
            empty += usize::from(row.is_empty());
            record(&mut hash, *id, row);
        }
        Ok(json!({
            "products":self.products, "mode":self.input.mode,
            "case":{
                "cutoff":self.input.cutoff,"query":self.input.query,"rows":self.ids.len(),
                "nonzeros":summary.nonzero,"empty_rows":empty,
                "logical_csr_bytes":summary.sparse_bytes,"sha256":hex::encode(hash.finalize())
            }
        }))
    }
}
