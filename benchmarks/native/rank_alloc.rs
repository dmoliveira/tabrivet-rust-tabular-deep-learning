//! Verify complete rankings and count warmed heap events outside the timers.
mod allocations;
mod rank_inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use rank_inputs::{Batch, Input, Query, Reader, fingerprint};
use serde_json::json;
use stats_alloc::Stats;
use std::hint::black_box;
use tabrivet::{Backend, Predictor};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: Input,
}

fn count(reader: &mut impl Reader, queries: &[Query<'_>]) -> Result<(Stats, u64)> {
    let mut check = 0u64;
    let before = ALLOCATOR.stats();
    for q in queries {
        reader.visit(q, |i, score| {
            let (i, score) = black_box((i, score));
            check = check.rotate_left(13) ^ i as u64 ^ score.to_bits();
        })?;
    }
    Ok((ALLOCATOR.stats() - before, check))
}

fn main() -> Result<()> {
    let input = Args::parse().input;
    let model = Predictor::load(&input.model(), Backend::Cpu)?;
    input.with_queries(&model, |queries| {
        controls(queries)?;
        let mut session = model.rank_session(10)?;
        let mut batch = Batch(&model, 10);
        let top = fingerprint(&mut batch, queries, 10)?;
        ensure!(top == fingerprint(&mut session, queries, 10)?);
        let bytes = session.buffer_bytes();
        let (a, x) = count(&mut batch, queries)?;
        let (b, y) = count(&mut session, queries)?;
        ensure!(
            x == y && session.buffer_bytes() == bytes,
            "changed reply or capacity"
        );
        ensure!(
            a.allocations >= queries.len() && b == Stats::default(),
            "unexpected allocations: {a:?}, {b:?}"
        );

        let k = 65536;
        let full = fingerprint(&mut Batch(&model, k), queries, k)?;
        ensure!(full == fingerprint(&mut model.rank_session(k)?, queries, k)?);
        let result = json!({
            "queries":queries.len(), "content_sha256":model.content_sha256(), "format":input.format(),
            "top_sha256":top, "full_sha256":full, "buffer_bytes":bytes,
            "batch":events(a), "session":events(b)
        });
        println!("{result}");
        Ok(())
    })
}
