//! Compare two exact-within-precision serving paths in separate processes.
mod call_clock;
#[path = "csr_cosine/clock.rs"]
mod clock;
#[path = "csr_cosine/inputs.rs"]
mod inputs;

use anyhow::Result;
use call_clock::ns;
use clap::{Parser, ValueEnum};
use clock::{Run, consume};
use inputs::{BUDGET, K, with_inputs};
use std::{path::PathBuf, time::Instant};
use tabrivet::{IndexPrecision, ranking::CosineIndex};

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

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    with_inputs(
        &args.data,
        args.precision,
        |requests, products, profiles| {
            let run = Run {
                requests,
                passes: args.passes,
                histogram: args.histogram,
                load_ns: ns(started),
                start: Instant::now(),
                include_active: true,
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
                    run.sparse(index.storage_bytes(), &profiles, index.session(K, BUDGET)?)
                }
            }
        },
    )
}
