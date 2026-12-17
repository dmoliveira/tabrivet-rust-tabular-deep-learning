//! Check the exact positive prefix, heap activity and live CSV volume.
mod allocations;
#[path = "inverted_cosine/index.rs"]
mod index;
#[path = "csr_cosine/inputs.rs"]
mod inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use index::{Index, Mode};
use inputs::{K, Requests, record, with_inputs};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, hint::black_box, path::PathBuf, process::Command};
use tabrivet::{IndexPrecision, matrix::CsrMatrix, ranking::SparseCosineSession};

const PROTOCOL: &[u8] = include_bytes!("../positive-cosine-protocol.md");
const ANCHORS: &[u8] = include_bytes!("../selected-history-anchors.json");

#[derive(Parser)]
struct Args {
    data: PathBuf,
    #[arg(value_enum)]
    precision: IndexPrecision,
    #[arg(value_enum)]
    mode: Mode,
    /// Path to the matching release live_shoppers example.
    #[arg(long)]
    live: PathBuf,
}

impl Args {
    // Child setup and CSV capture are outside the search counters.
    fn csv(&self, shoppers: &str, positive: bool) -> Result<Value> {
        let out = Command::new(&self.live)
            .arg("--data")
            .arg(&self.data)
            .args(["--before", "304", "--top-k", "50", "--shopper", shoppers])
            .arg("--precision")
            .arg(match self.precision {
                IndexPrecision::F32 => "f32",
                IndexPrecision::Int8 => "int8",
            })
            .args(matches!(self.mode, Mode::Postings).then_some("--inverted"))
            .args(positive.then_some("--positive-only"))
            .output()?;
        ensure!(
            out.status.success(),
            "live_shoppers: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(json!({
            "bytes":out.stdout.len(),
            "sha256":hex::encode(Sha256::digest(&out.stdout))
        }))
    }
}

struct Batch<'a> {
    requests: Requests<'a>,
    profiles: CsrMatrix,
    ids: Vec<usize>,
}

impl Batch<'_> {
    fn check(&mut self, index: &Index, session: &mut SparseCosineSession<'_>) -> Result<Value> {
        let mut full = index.session(K)?;
        session.set_positive_only(true);
        let mut hash = Sha256::new();
        let (mut results, mut shortened, mut empty) = (0, 0, 0);
        let original = self.requests.verify(|i, reference| {
            self.requests.eligible(i, &mut self.ids)?;
            let q = self.profiles.row(i)?;
            let list = full.search_within(q, &self.ids)?;
            let prefix = session.search_within(q, &self.ids)?;
            let expected = list.iter().take_while(|h| h.1 > 0.);
            let bits = |&(id, score): &(usize, f64)| (id, score.to_bits());
            ensure!(
                list.len() == self.ids.len().min(K)
                    && prefix.iter().map(bits).eq(expected.map(bits)),
                "changed positive prefix at row {i}"
            );
            results += record(&mut hash, prefix);
            shortened += usize::from(prefix.len() < list.len());
            empty += usize::from(prefix.is_empty());
            Ok(record(reference, list))
        })?;
        Ok(json!({
            "full": original, "positive": {"results":results, "shortened":shortened,
                "empty":empty, "answers_sha256":hex::encode(hash.finalize())}
        }))
    }

    fn probe(&mut self, session: &mut SparseCosineSession<'_>, positive: bool) -> Result<Value> {
        let mut results = 0;
        session.set_positive_only(positive);
        let before = ALLOCATOR.stats();
        for i in 0..self.requests.case.shoppers {
            self.requests.eligible(i, &mut self.ids)?;
            let hits = session.search_within(self.profiles.row(i)?, &self.ids)?;
            results += black_box(hits).len();
        }
        let after = ALLOCATOR.stats();
        ensure!(after == before, "search allocated");
        Ok(json!({"results":results,"events":events(after-before)}))
    }

    fn positive_pairs(&mut self, index: &Index) -> Result<usize> {
        let mut all = index.session(self.requests.case.items)?;
        all.set_positive_only(true);
        let mut n = 0;
        for i in 0..self.requests.case.shoppers {
            self.requests.eligible(i, &mut self.ids)?;
            let hits = all.search_within(self.profiles.row(i)?, &self.ids)?;
            ensure!(hits.iter().all(|h| h.1 > 0.));
            n += hits.len();
        }
        Ok(n)
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(size_of::<usize>() == 8 && env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"));
    let anchors: Value = serde_json::from_slice(ANCHORS)?;
    with_inputs(
        &args.data,
        args.precision,
        |requests, products, profiles| {
            let case = requests.case;
            let reference = anchors["catalogs"]
                .as_array()
                .context("missing catalogs")?
                .iter()
                .find(|r| r["products"] == case.items)
                .context("unknown catalog")?;
            for name in ["catalog", "events"] {
                let bytes = fs::read(args.data.join(format!("{name}.csv")))?;
                ensure!(reference["csv_sha256"][name] == hex::encode(Sha256::digest(bytes)));
            }
            let index = Index::new(requests.sparse_index(products)?, args.mode)?;
            let mut session = index.session(K)?;
            let bytes = session.buffer_bytes();
            let mut batch = Batch {
                requests,
                profiles,
                ids: Vec::with_capacity(case.active),
            };
            let answers = batch.check(&index, &mut session)?;
            controls(batch.requests.shoppers)?;
            let full = batch.probe(&mut session, false)?;
            let positive = batch.probe(&mut session, true)?;
            ensure!(
                full["results"] == case.results
                    && positive["results"] == answers["positive"]["results"]
            );
            ensure!(answers == batch.check(&index, &mut session)?);
            ensure!(bytes == session.buffer_bytes() && batch.ids.capacity() == case.active);
            let pairs = batch.positive_pairs(&index)?;
            let shoppers = batch
                .requests
                .shoppers
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let csv = [args.csv(&shoppers, false)?, args.csv(&shoppers, true)?];
            let mode = match args.mode {
                Mode::Rows => "rows",
                Mode::Postings => "postings",
            };
            println!(
                "{}",
                json!({
                    "protocol_sha256":hex::encode(Sha256::digest(PROTOCOL)),
                    "mode":mode,"calls":case.shoppers,"answers":answers,"csv":csv,
                    "index_bytes":index.storage_bytes(),"caller_bytes":bytes + case.active * size_of::<usize>(),
                    "pairs":[case.eligible_pairs,pairs],"probes":[full,positive]
                })
            );
            Ok(())
        },
    )
}
