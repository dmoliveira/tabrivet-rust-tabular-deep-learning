//! Count Rust allocator events in a separate process, never in a timer.
mod messages;

use anyhow::{Result, ensure};
use clap::Parser;
use messages::{Input, Reader};
use serde_json::{Value, json};
use stats_alloc::{INSTRUMENTED_SYSTEM, Stats, StatsAlloc};
use std::{alloc::System, hint::black_box};
use tabrivet::text::Predictor;

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: Input,
}

fn controls(docs: &[String]) -> Result<()> {
    let before = ALLOCATOR.stats();
    for doc in docs {
        black_box(doc.as_str());
    }
    ensure!(ALLOCATOR.stats() == before, "non-quiet traversal");
    let mut probe = vec![0u8; black_box(64)];
    probe.reserve(black_box(probe.capacity()));
    drop(black_box(probe));
    let diff = ALLOCATOR.stats() - before;
    ensure!(
        diff.allocations > 0 && diff.reallocations > 0 && diff.deallocations > 0,
        "allocator control failed"
    );
    Ok(())
}

fn count(reader: &mut impl Reader, docs: &[&str]) -> Result<(Stats, u64)> {
    let mut check = 0u64;
    let before = ALLOCATOR.stats();
    for doc in docs {
        reader.read(doc, |row| {
            for p in black_box(row) {
                check = check.rotate_left(7) ^ u64::from(p.to_bits());
            }
        })?;
    }
    Ok((ALLOCATOR.stats() - before, check))
}

fn events(s: Stats) -> Value {
    json!({
        "allocations": s.allocations, "reallocations": s.reallocations, "frees": s.deallocations,
        "allocated_bytes": s.bytes_allocated, "freed_bytes": s.bytes_deallocated
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let docs = args.input.messages()?;
    let model = Predictor::load(&args.input.model)?;
    let mut session = model.session()?;
    controls(&docs)?;
    let all: Vec<_> = docs.iter().map(String::as_str).collect();
    let (ascii, unicode): (Vec<_>, Vec<_>) = all.iter().copied().partition(|s| s.is_ascii());
    let mut owned = &model;
    ensure!(count(&mut owned, &all)?.1 == count(&mut session, &all)?.1);
    let capacity = session.buffer_bytes();
    let mut result = json!({"content_sha256": model.content_sha256(), "buffer_bytes": capacity});
    for (key, rows) in [("ascii", ascii), ("non_ascii", unicode), ("all", all)] {
        let (a, x) = count(&mut owned, &rows)?;
        let (b, y) = count(&mut session, &rows)?;
        ensure!(
            x == y && session.buffer_bytes() == capacity,
            "changed output or capacity"
        );
        ensure!(
            rows.is_empty() || a.allocations >= rows.len(),
            "missing owned allocations"
        );
        ensure!(
            key != "ascii" || b == Stats::default(),
            "warmed ASCII allocated: {b:?}"
        );
        result[key] = json!({"calls": rows.len(), "owned": events(a), "session": events(b)});
    }
    println!("{result}");
    Ok(())
}
