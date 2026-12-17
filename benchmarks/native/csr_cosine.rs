//! Compare two exact-within-precision serving paths in separate processes.
mod call_clock;
#[path = "csr_cosine/inputs.rs"]
mod inputs;

use anyhow::{Result, ensure};
use call_clock::{measure, ns};
use clap::{Parser, ValueEnum};
use inputs::{BUDGET, K, Requests, with_inputs};
use serde_json::json;
use sha2::Sha256;
use std::{hint::black_box, path::PathBuf, time::Instant};
use tabrivet::{IndexPrecision, ProcessMemory, ranking::CosineIndex};

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Dense,
    Csr,
}

#[derive(Parser)]
struct Args {
    data: PathBuf,
    #[arg(value_enum)]
    precision: IndexPrecision,
    #[arg(value_enum)]
    mode: Mode,
    passes: usize,
    #[arg(long)]
    histogram: bool,
}

fn consume(hits: &[(usize, f64)], hash: Option<&mut Sha256>) -> usize {
    if let Some(hash) = hash {
        inputs::record(hash, hits)
    } else {
        black_box(hits).len()
    }
}

struct Run<'a> {
    args: &'a Args,
    requests: Requests<'a>,
    load_ns: u64,
    start: Instant,
}

impl Run<'_> {
    fn measure(
        &self,
        index_bytes: usize,
        profile_bytes: usize,
        session_bytes: usize,
        mut search: impl FnMut(usize, &[usize], Option<&mut Sha256>) -> Result<usize>,
    ) -> Result<()> {
        let case = self.requests.case;
        ensure!(self.args.passes == case.passes, "wrong pass count");
        let mut ids = Vec::with_capacity(case.active);
        let setup_ns = ns(self.start);
        let mut call = |i, hash: Option<&mut Sha256>| {
            self.requests.eligible(i, &mut ids)?;
            let hits = search(i, &ids, hash)?;
            ensure!(hits == K.min(ids.len()), "wrong result count for row {i}");
            Ok(hits)
        };
        let start = Instant::now();
        call(0, None)?;
        let first_ns = ns(start);
        let mut output = self.requests.verify(|i, hash| call(i, Some(hash)))?;
        let rows: Vec<_> = (0..case.shoppers).collect();
        let mut results = 0;
        let mut timing = measure(&rows, case.passes, self.args.histogram, |&i| {
            results += call(i, None)?;
            Ok(())
        })?;
        ensure!(
            results == case.passes * case.results,
            "incomplete timed pass"
        );
        ensure!(ids.capacity() == case.active);
        let id_bytes = 2 * ids.capacity() * size_of::<usize>();
        output["index_bytes"] = index_bytes.into();
        output["profile_bytes"] = profile_bytes.into();
        output["session_bytes"] = session_bytes.into();
        output["id_bytes"] = id_bytes.into();
        timing["buffer_bytes"] = (id_bytes + session_bytes).into();
        timing["load_ns"] = self.load_ns.into();
        timing["setup_ns"] = setup_ns.into();
        timing["first_ns"] = first_ns.into();
        timing["output"] = output;
        timing["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
        println!("{timing}");
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    with_inputs(
        &args.data,
        args.precision,
        |requests, products, profiles| {
            let run = Run {
                args: &args,
                requests,
                load_ns: ns(started),
                start: Instant::now(),
            };
            match args.mode {
                Mode::Dense => {
                    let queries = profiles.to_dense(BUDGET)?;
                    drop(profiles);
                    let catalog = products.to_dense(BUDGET)?;
                    drop(products);
                    let index = match args.precision {
                        IndexPrecision::F32 => CosineIndex::from_embeddings(catalog)?,
                        IndexPrecision::Int8 => {
                            let index = CosineIndex::quantized(catalog.rows())?;
                            drop(catalog);
                            index
                        }
                    };
                    run.measure(
                        index.storage_bytes(),
                        size_of_val(queries.as_flat()),
                        0,
                        |i, ids, hash| {
                            let hits = index.search_within(queries.row(i)?, ids, K)?;
                            Ok(consume(&hits, hash))
                        },
                    )
                }
                Mode::Csr => {
                    let index = run.requests.sparse_index(products)?;
                    let mut session = index.session(K, BUDGET)?;
                    let bytes = session.buffer_bytes();
                    run.measure(
                        index.storage_bytes(),
                        profiles.summary().sparse_bytes,
                        bytes,
                        |i, ids, hash| {
                            let hits = session.search_within(profiles.row(i)?, ids)?;
                            Ok(consume(hits, hash))
                        },
                    )?;
                    ensure!(session.buffer_bytes() == bytes, "workspace grew");
                    Ok(())
                }
            }
        },
    )
}
