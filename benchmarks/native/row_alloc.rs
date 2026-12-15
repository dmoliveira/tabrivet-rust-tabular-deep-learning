//! Count a complete warmed pass. Check every hidden value outside the probe.
mod allocations;
mod row_inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::Result;
use clap::Parser;
use row_inputs::{Input, Request};
use serde_json::json;
use sha2::{Digest, Sha256};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: Input,
}

fn main() -> Result<()> {
    let input = Args::parse().input;
    let model = input.load()?;
    let requests = input.requests(&model)?;
    controls(&requests)?;
    let output = input.verify(&model, &requests)?;
    let before = ALLOCATOR.stats();
    for x in &requests {
        x.consume(&model)?;
    }
    let counts = events(ALLOCATOR.stats() - before);
    let mut hash = Sha256::new();
    for x in &requests {
        let hidden;
        let vectors = match x {
            Request::Dense(d) => {
                hidden = model.embed_transformed(d)?;
                &hidden
            }
            Request::Csr(c) => {
                hidden = model.embed_sparse(c)?;
                &hidden
            }
            Request::Embeddings(v) => v,
        };
        for value in vectors.as_flat() {
            hash.update(value.to_le_bytes());
        }
    }
    let result = json!({
        "output":output, "hidden_sha256":hex::encode(hash.finalize()), "events":counts
    });
    println!("{result}");
    Ok(())
}
