//! Probe heap use for one shopper at a time. The paired timers never link this allocator.
mod allocations;
#[path = "selected_history/fixture.rs"]
mod fixture;
#[path = "../../examples/retail/mod.rs"]
mod retail;
#[path = "selected_history/rows.rs"]
mod rows;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use fixture::{DIGEST, List};
use rows::{BUDGET, record};
use serde_json::json;
use sha2::{Digest, Sha256};
use stats_alloc::Stats;
use std::{hint::black_box, path::PathBuf};
use tabrivet::{
    baskets::{HistorySession, PurchaseLog},
    features::Tfidf,
};

const PROTOCOL: &[u8] = include_bytes!("../history-session-protocol.md");

#[derive(Parser)]
struct Args {
    /// Either frozen Retail catalog, with its complete event file.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
}

impl List {
    fn visit(
        &self,
        log: &PurchaseLog,
        mut session: Option<&mut HistorySession<'_>>,
        mut consume: impl FnMut(u64, &[(u32, f32)]),
    ) -> Result<()> {
        for &id in &self.ids {
            if let Some(reader) = session.as_deref_mut() {
                consume(id, reader.row(self.case.cutoff, id));
            } else {
                let owned = log.history_for(self.case.cutoff, &[id], BUDGET)?;
                consume(id, owned.row(0)?);
            }
        }
        Ok(())
    }

    fn check(&self, log: &PurchaseLog, session: &mut HistorySession<'_>) -> Result<()> {
        for reader in [None, Some(session)] {
            let mut hash = Sha256::new();
            self.visit(log, reader, |id, row| record(&mut hash, id, row))?;
            ensure!(
                self.ids.len() == self.case.rows
                    && hex::encode(hash.finalize()) == self.case.sha256,
                "changed counts or order at day {}",
                self.case.cutoff
            );
        }
        Ok(())
    }

    fn probe(&self, log: &PurchaseLog, session: Option<&mut HistorySession<'_>>) -> Result<Stats> {
        let (mut cells, mut empty) = (0, 0);
        let before = ALLOCATOR.stats();
        self.visit(log, session, |_, row| {
            let n = black_box(row).len();
            cells += n;
            empty += usize::from(n == 0);
        })?;
        let diff = ALLOCATOR.stats() - before;
        ensure!(
            cells == self.case.nonzeros && empty == self.case.empty_rows,
            "incomplete pass"
        );
        Ok(diff)
    }
}

fn main() -> Result<()> {
    let Args { data } = Args::parse();
    let (
        retail::Retail {
            names,
            events: visits,
        },
        lists,
    ) = fixture::load(&data)?;
    let products = names.len();
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text, visits)?;
    let bytes = log.history_session_bytes();
    ensure!(bytes == 12 * products && log.history_session(bytes - 1).is_err());
    let mut reader = log.history_session(bytes)?;
    controls(&lists[2].ids)?;
    for list in &lists {
        list.check(&log, &mut reader)?;
    }
    let mut probes = Vec::new();
    for list in &lists {
        let owned = list.probe(&log, None)?;
        let borrowed = list.probe(&log, Some(&mut reader))?;
        ensure!(
            owned.allocations >= list.ids.len()
                && owned.allocations == owned.deallocations
                && owned.bytes_allocated == owned.bytes_deallocated,
            "unbalanced owned control"
        );
        ensure!(
            borrowed == Stats::default() && reader.buffer_bytes() == bytes,
            "session allocated"
        );
        probes.push(json!({"case":list.case, "owned":events(owned), "borrowed":events(borrowed)}));
    }
    for list in lists.iter().rev() {
        list.check(&log, &mut reader)?;
    }
    ensure!(reader.buffer_bytes() == bytes, "workspace grew");
    println!(
        "{}",
        json!({
            "protocol_sha256":hex::encode(Sha256::digest(PROTOCOL)),
            "anchors_sha256":DIGEST, "products":products, "buffer_bytes":bytes, "probes":probes
        })
    );
    Ok(())
}
