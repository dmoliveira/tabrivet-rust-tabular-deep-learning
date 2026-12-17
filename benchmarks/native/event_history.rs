//! Count construction and drop separately so verification cannot affect
//! retention. The four probes cover indexes, CSV, windows and reports.
mod allocations;
#[path = "../../examples/retail/checksum.rs"]
mod checksum;
#[path = "selected_history/fixture.rs"]
mod fixture;
#[path = "event_history/reference.rs"]
mod reference;
#[path = "event_history/reports.rs"]
mod reports;
#[path = "../../examples/retail/mod.rs"]
mod retail;
#[path = "selected_history/rows.rs"]
mod rows;
#[path = "event_history/window.rs"]
mod window;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use fixture::{DIGEST, List};
use retail::Retail;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    env,
    hint::black_box,
    path::{Path, PathBuf},
};
use tabrivet::{
    baskets::{PurchaseHistory, PurchaseLog},
    features::Tfidf,
};

const PROTOCOL: &[u8] = include_bytes!("../event-history-protocol.md");
const CSV_PROTOCOL: &[u8] = include_bytes!("../history-csv-protocol.md");

#[derive(Parser)]
struct Args {
    /// Either pinned Online Retail catalog, with its complete event file.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Compare full CSV imports instead of constructors on in-memory events.
    #[arg(long)]
    csv: bool,
    /// Extract aligned counts and labels from an already built index.
    #[arg(long, conflicts_with = "csv")]
    window: bool,
    /// Evaluate the same CSR scores via ranked lists and direct prefixes.
    #[arg(long, conflicts_with_all = ["csv", "window"])]
    reports: bool,
}

fn probe<T>(
    name: &str,
    minimum: usize,
    build: impl FnOnce() -> Result<T>,
    verify: impl FnOnce(&T) -> Result<Value>,
) -> Result<Value> {
    let before = ALLOCATOR.stats();
    let output = black_box(build()?);
    let built = ALLOCATOR.stats() - before;
    let answers = verify(&output)?;
    let before_drop = ALLOCATOR.stats();
    drop(black_box(output));
    let released = ALLOCATOR.stats() - before_drop;
    ensure!(
        released.allocations == 0
            && released.reallocations == 0
            && built.allocations == built.deallocations + released.deallocations
            && built.bytes_allocated == built.bytes_deallocated + released.bytes_deallocated
            && released.bytes_deallocated >= minimum,
        "unbalanced {name} construction"
    );
    Ok(json!({
        "method":name,"build":events(built),"drop":events(released),
        "retained_bytes":released.bytes_deallocated,"answers":answers
    }))
}

struct Inputs {
    retail: Retail,
    lists: [List; 6],
    event_bytes: usize,
}

impl Inputs {
    fn verify(&self, history: &PurchaseHistory) -> Result<Value> {
        let products = self.retail.names.len();
        let budget = products * 12;
        ensure!(
            history.item_count() == products
                && history.storage_bytes() == self.event_bytes
                && history.history_session_bytes() == budget,
            "unexpected history or caller size"
        );
        let mut session = history.history_session(budget)?;
        let mut answers = Vec::new();
        for List { ids, case } in &self.lists {
            let owned = history.history_for(case.cutoff, ids, rows::BUDGET)?;
            let summary = owned.summary();
            let mut empty = 0;
            let mut hash = Sha256::new();
            for (i, &id) in ids.iter().enumerate() {
                let row = session.row(case.cutoff, id);
                ensure!(owned.row(i)? == row, "different borrowed counts");
                empty += usize::from(row.is_empty());
                rows::record(&mut hash, id, row);
            }
            let digest = hex::encode(hash.finalize());
            ensure!(
                owned.shape() == (case.rows, products)
                    && summary.nonzero == case.nonzeros
                    && empty == case.empty_rows
                    && summary.sparse_bytes == case.logical_csr_bytes
                    && digest == case.sha256,
                "changed request at day {}",
                case.cutoff
            );
            answers.push(digest);
        }
        ensure!(session.buffer_bytes() == budget);
        let mut windows = Vec::new();
        for day in [121, 304] {
            let range = day - 7..day;
            let expected = self
                .retail
                .events
                .iter()
                .filter(|e| range.contains(&e.0))
                .map(|e| e.2)
                .collect::<BTreeSet<_>>();
            let active = history.purchased_items(range)?;
            ensure!(
                active.iter().copied().eq(expected),
                "different active products"
            );
            let mut hash = Sha256::new();
            for &id in &active {
                hash.update((id as u32).to_le_bytes());
            }
            windows.push(
                json!({"before":day,"active":active.len(),"sha256":hex::encode(hash.finalize())}),
            );
        }
        Ok(json!({"counts_sha256":answers,"windows":windows}))
    }

    fn measure<T>(
        &self,
        name: &str,
        build: impl FnOnce() -> Result<T>,
        history: impl Fn(&T) -> &PurchaseHistory,
    ) -> Result<Value> {
        probe(name, self.event_bytes, build, |item| {
            self.verify(history(item))
        })
    }

    fn imports(&self, path: &Path) -> Result<Value> {
        const LIMIT: u32 = 1_000_000;
        let products = self.retail.names.len();
        let file_bytes = path.metadata()?.len();
        let collect = || {
            let events = csv::Reader::from_path(path)?
                .deserialize()
                .collect::<csv::Result<Vec<_>>>()?;
            PurchaseHistory::new(products, events)
        };
        let stream = || PurchaseHistory::from_csv(path, products, LIMIT);
        controls(&self.retail.events)?;
        let probes = [
            self.measure("collect", collect, |h| h)?,
            self.measure("stream", stream, |h| h)?,
        ];
        ensure!(probes[0]["answers"] == probes[1]["answers"]);
        Ok(json!({
            "protocol_sha256":hex::encode(Sha256::digest(CSV_PROTOCOL)),
            "anchors_sha256":DIGEST,"products":products,
            "file_bytes":file_bytes,"events":self.retail.events.len(),"max_events":LIMIT,
            "event_bytes":self.event_bytes,"probes":probes
        }))
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        size_of::<usize>() == 8 && env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"),
        "use a 64-bit host with RAYON_NUM_THREADS=1"
    );
    let (retail, lists) = fixture::load(&args.data)?;
    let products = retail.names.len();
    let (event_bytes, product_bytes) = match products {
        128 => (380_232, 5_680),
        2877 => (1_278_888, 125_136),
        _ => anyhow::bail!("unknown catalog"),
    };
    let inputs = Inputs {
        retail,
        lists,
        event_bytes,
    };
    if args.reports {
        println!("{}", reports::study(&inputs)?);
        return Ok(());
    }
    if args.window {
        println!("{}", window::study(&inputs)?);
        return Ok(());
    }
    if args.csv {
        let report = inputs.imports(&args.data.join("events.csv"))?;
        black_box(&inputs);
        println!("{report}");
        return Ok(());
    }
    let names = &inputs.retail.names;
    let fit = || Tfidf::fit(names, 16_384)?.transform(names);
    let original = fit()?;
    ensure!(original.summary().sparse_bytes == product_bytes);
    let visits = || inputs.retail.events.iter().copied();
    controls(&inputs.retail.events)?;
    let probes = [
        inputs.measure(
            "fit",
            || PurchaseLog::from_sparse(fit()?, visits()),
            PurchaseLog::purchases,
        )?,
        inputs.measure(
            "clone",
            || PurchaseLog::from_sparse(original.clone(), visits()),
            PurchaseLog::purchases,
        )?,
        inputs.measure("events", || PurchaseHistory::new(products, visits()), |h| h)?,
    ];
    black_box((&original, &inputs));
    println!(
        "{}",
        json!({
            "protocol_sha256":hex::encode(Sha256::digest(PROTOCOL)),"anchors_sha256":DIGEST,
            "products":products,"event_bytes":event_bytes,"product_bytes":product_bytes,
            "probes":probes
        })
    );
    Ok(())
}
