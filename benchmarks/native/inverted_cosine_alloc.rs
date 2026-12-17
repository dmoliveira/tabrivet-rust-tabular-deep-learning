//! Count one top-50 pass. Audit all eligible overlaps outside the counters.
mod allocations;
#[path = "inverted_cosine/index.rs"]
mod index;
#[path = "csr_cosine/inputs.rs"]
mod inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use index::{Index, Mode};
use inputs::{K, Requests, rank::record_ids, record, with_inputs};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{hint::black_box, path::PathBuf};
use tabrivet::{IndexPrecision, matrix::CsrMatrix};

#[derive(Parser)]
struct Args {
    data: PathBuf,
    #[arg(value_enum)]
    precision: IndexPrecision,
    #[arg(value_enum)]
    mode: Mode,
}

fn overlap(index: &Index, requests: &Requests<'_>, profiles: &CsrMatrix) -> Result<Value> {
    let case = requests.case;
    let mut all = index.session(case.items)?;
    let mut hash = Sha256::new();
    let mut ids = Vec::with_capacity(case.active);
    let (mut shared, mut zeros, mut enough) = (0, 0, 0);
    let (mut features, mut visits) = (0, 0);
    for (i, &shopper) in requests.shoppers.iter().enumerate() {
        let q = profiles.row(i)?;
        if let Index::Postings(words) = index {
            let (n, v) = words.posting_counts(q)?;
            features += n;
            visits += v;
        }
        requests.eligible(i, &mut ids)?;
        let hits = all.search_within(q, &ids)?;
        ensure!(hits.len() == ids.len() && hits.iter().all(|&(_, s)| s >= 0.));
        // Only for this nonnegative TF-IDF catalog: a positive dot is
        // equivalent to an overlap in the selected encoding.
        ids.clear();
        ids.extend(hits.iter().take_while(|h| h.1 > 0.).map(|h| h.0));
        ids.sort_unstable();
        record_ids(&mut hash, shopper, &ids);
        shared += ids.len();
        enough += usize::from(ids.len() >= K);
        zeros += hits.len().min(K) - ids.len().min(K);
    }
    let work = match index {
        Index::Rows(_) => Value::Null,
        Index::Postings(_) => json!({"query_nonzeros":features,"posting_visits":visits}),
    };
    Ok(json!({
        "shared":shared,"disjoint":case.eligible_pairs-shared,"zeros":zeros,"at_least_k":enough,
        "sha256":hex::encode(hash.finalize()),"work":work
    }))
}

fn main() -> Result<()> {
    let args = Args::parse();
    with_inputs(
        &args.data,
        args.precision,
        |requests, products, profiles| {
            let index = Index::new(requests.sparse_index(products)?, args.mode)?;
            let mut session = index.session(K)?;
            let case = requests.case;
            let mut ids = Vec::with_capacity(case.active);
            let bytes = session.buffer_bytes();
            controls(requests.shoppers)?;
            let mut pass = |hash: Option<&mut Sha256>, i| {
                requests.eligible(i, &mut ids)?;
                let hits = session.search_within(profiles.row(i)?, &ids)?;
                ensure!(hits.len() == K.min(ids.len()), "wrong depth");
                Ok(match hash {
                    Some(h) => record(h, hits),
                    None => black_box(hits).len(),
                })
            };
            let output = requests.verify(|i, hash| pass(Some(hash), i))?;
            let mut results = 0;
            let before = ALLOCATOR.stats();
            for i in 0..case.shoppers {
                results += pass(None, i)?;
            }
            let after = ALLOCATOR.stats();
            ensure!(
                before == after && results == case.results,
                "changed heap or depth"
            );
            ensure!(output == requests.verify(|i, hash| pass(Some(hash), i))?);
            ensure!(ids.capacity() == case.active && session.buffer_bytes() == bytes);
            let id_bytes = ids.capacity() * size_of::<usize>();
            let overlap = overlap(&index, &requests, &profiles)?;
            println!(
                "{}",
                json!({
                    "output":output,"overlap":overlap,"calls":case.shoppers,
                    "index_bytes":index.storage_bytes(),"profile_bytes":profiles.summary().sparse_bytes,
                    "buffer_bytes":bytes+id_bytes,"events":events(after-before)
                })
            );
            Ok(())
        },
    )
}
