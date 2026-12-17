//! Caller bytes, ordered answers and posting work for two workspace sizes.
mod allocations;
#[path = "csr_cosine/inputs.rs"]
mod inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use inputs::{BUDGET, K, Requests, record, with_inputs};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, hint::black_box, path::PathBuf, process::Command};
use tabrivet::{
    IndexPrecision,
    matrix::CsrMatrix,
    ranking::{InvertedCosineIndex, SparseCosineSession},
};

const PROTOCOL: &[u8] = include_bytes!("../tiled-cosine-protocol.md");
const REFERENCES: &str = include_str!("../results/positive-cosine.jsonl");

#[derive(Parser)]
struct Args {
    data: PathBuf,
    #[arg(value_enum)]
    precision: IndexPrecision,
    /// Matching release live_shoppers example for the two CSV checks.
    #[arg(long)]
    live: PathBuf,
}

struct Batch<'a> {
    index: InvertedCosineIndex,
    requests: Requests<'a>,
    profiles: CsrMatrix,
    reference: Value,
}

impl Batch<'_> {
    fn verify(&self, s: &mut SparseCosineSession<'_>, ids: &mut Vec<usize>) -> Result<()> {
        let mut hash = Sha256::new();
        let mut results = 0;
        let full = self.requests.verify(|i, full| {
            self.requests.eligible(i, ids)?;
            let row = self.profiles.row(i)?;
            s.set_positive_only(true);
            results += record(&mut hash, s.search_within(row, ids)?);
            s.set_positive_only(false);
            Ok(record(full, s.search_within(row, ids)?))
        })?;
        let answers = &self.reference["answers"];
        ensure!(
            full == answers["full"]
                && results == answers["positive"]["results"]
                && hex::encode(hash.finalize()) == answers["positive"]["answers_sha256"],
            "changed ranking or positive prefix"
        );
        Ok(())
    }

    // Only ownership of the session and the eligible-ID buffer is measured
    // at setup/drop. Validation, JSON and work accounting stay outside.
    fn probe(&self, width: usize) -> Result<Value> {
        let case = self.requests.case;
        let size = self.index.tiled_session_bytes(K, width)?;
        let before = ALLOCATOR.stats();
        let mut ids = Vec::with_capacity(case.active);
        let mut s = if width == case.items {
            self.index.session(K, size)?
        } else {
            self.index.tiled_session(K, width, size)?
        };
        let setup = ALLOCATOR.stats() - before;
        self.verify(&mut s, &mut ids)?;

        let mut results = 0;
        let before = ALLOCATOR.stats();
        for i in 0..case.shoppers {
            self.requests.eligible(i, &mut ids)?;
            let hits = s.search_within(self.profiles.row(i)?, &ids)?;
            results += black_box(hits).len();
        }
        let after = ALLOCATOR.stats();
        ensure!(
            before == after && results == case.results,
            "heap activity or changed depth"
        );

        self.verify(&mut s, &mut ids)?;
        ensure!(s.buffer_bytes() == size && ids.capacity() == case.active);
        let caller = size + ids.capacity() * size_of::<usize>();
        let before_drop = ALLOCATOR.stats();
        drop(black_box((s, ids)));
        let released = ALLOCATOR.stats() - before_drop;
        ensure!(
            released.allocations == 0
                && released.reallocations == 0
                && setup.allocations == setup.deallocations + released.deallocations
                && setup.bytes_allocated == setup.bytes_deallocated + caller
                && released.bytes_deallocated == caller,
            "retained bytes or drop balance changed"
        );
        Ok(json!({
            "width":width,"caller_bytes":caller,"setup":events(setup),
            "search":events(after-before),"drop":events(released),"work":self.work(width)?
        }))
    }

    fn work(&self, width: usize) -> Result<Value> {
        let mut ids = Vec::with_capacity(self.requests.case.active);
        let (mut tiles, mut sums, mut lists, mut visits, mut eligible) = (0, 0, 0, 0, 0);
        for i in 0..self.requests.case.shoppers {
            self.requests.eligible(i, &mut ids)?;
            let query = self.profiles.row(i)?;
            let mut count = 0;
            for tile in self.index.posting_tiles_within(query, &ids, width)? {
                tiles += 1;
                sums += tile.span.len();
                lists += tile.lists;
                visits += tile.visits;
                count += tile.eligible;
            }
            ensure!(count == ids.len());
            for (_, products) in self.index.posting_lists(query)? {
                eligible += products
                    .iter()
                    .filter(|&&p| ids.binary_search(&(p as usize)).is_ok())
                    .count();
            }
        }
        Ok(json!({"tiles":tiles,"sums":sums,"lists":lists,"visits":visits,"eligible":eligible}))
    }

    fn exports(&self, args: &Args, width: usize) -> Result<()> {
        let shoppers = self
            .requests
            .shoppers
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        for i in 0..2 {
            let out = Command::new(&args.live)
                .arg("--data")
                .arg(&args.data)
                .args([
                    "--before",
                    "304",
                    "--top-k",
                    "50",
                    "--shopper",
                    &shoppers,
                    "--inverted",
                    "--precision",
                    self.reference["answers"]["full"]["precision"]
                        .as_str()
                        .context("precision")?,
                ])
                .args(["--tile-products", &width.to_string()])
                .args((i == 1).then_some("--positive-only"))
                .output()?;
            let csv = &self.reference["csv"][i];
            ensure!(
                out.status.success()
                    && out.stdout.len() == csv["bytes"]
                    && hex::encode(Sha256::digest(out.stdout)) == csv["sha256"],
                "changed live CSV {i}"
            );
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(size_of::<usize>() == 8 && env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"));
    let anchors: Value = serde_json::from_str(include_str!("../selected-history-anchors.json"))?;
    with_inputs(
        &args.data,
        args.precision,
        |requests, products, profiles| {
            let case = requests.case;
            let catalog = usize::from(case.items == 2877);
            for name in ["catalog", "events"] {
                let raw = fs::read(args.data.join(format!("{name}.csv")))?;
                ensure!(
                    anchors["catalogs"][catalog]["csv_sha256"][name]
                        == hex::encode(Sha256::digest(raw))
                );
            }
            let i = catalog * 2 + usize::from(args.precision == IndexPrecision::Int8);
            let reference: Value = serde_json::from_str(
                REFERENCES
                    .lines()
                    .nth(i * 2 + 1)
                    .context("missing reference")?,
            )?;
            let index = requests.sparse_index(products)?.into_inverted(BUDGET)?;
            ensure!(
                reference["mode"] == "postings"
                    && reference["index_bytes"] == index.storage_bytes()
            );
            controls(requests.shoppers)?;
            let batch = Batch {
                index,
                requests,
                profiles,
                reference,
            };
            let width = [32, 512][catalog];
            let whole = batch.probe(case.items)?;
            let tiled = batch.probe(width)?;
            batch.exports(&args, width)?;
            ensure!(whole["caller_bytes"] == batch.reference["caller_bytes"]);
            println!(
                "{}",
                json!({
                    "protocol_sha256":hex::encode(Sha256::digest(PROTOCOL)), "calls":case.shoppers,
                    "answers":batch.reference["answers"],"csv":batch.reference["csv"],
                    "index_bytes":batch.index.storage_bytes(),"whole":whole,"tiled":tiled
                })
            );
            Ok(())
        },
    )
}
