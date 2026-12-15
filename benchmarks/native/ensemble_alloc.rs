//! Count one complete warmed pass, including dropping owned predictions.
mod allocations;
mod ensemble_inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::Result;
use clap::Parser;
use ensemble_inputs::Input;
use serde_json::json;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: Input,
}

fn main() -> Result<()> {
    let input = Args::parse().input;
    let mean = input.load()?;
    input.with_requests(&mean, |requests| {
        controls(requests)?;
        let output = input.verify(&mean, requests)?;
        let before = ALLOCATOR.stats();
        for request in requests {
            request.consume(&mean)?;
        }
        let counts = events(ALLOCATOR.stats() - before);
        println!("{}", json!({"output":output,"events":counts}));
        Ok(())
    })
}
