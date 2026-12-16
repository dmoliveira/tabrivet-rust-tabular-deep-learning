//! Count Rust allocator events in a separate process, never in a timer.
mod allocations;
mod messages;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use messages::{Input, Pair, Part, Reader};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use stats_alloc::Stats;
use std::hint::black_box;
use tabrivet::text::Predictor;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: Input,
    /// Check both ways to obtain probabilities and vectors on the same corpus.
    #[arg(long)]
    pair: bool,
}

fn count(reader: &mut impl Reader, docs: &[&str]) -> Result<(Stats, u64)> {
    let mut check = 0u64;
    let before = ALLOCATOR.stats();
    for doc in docs {
        reader.read(doc, |_, row| {
            for p in black_box(row) {
                check = check.rotate_left(7) ^ u64::from(p.to_bits());
            }
            Ok(())
        })?;
    }
    Ok((ALLOCATOR.stats() - before, check))
}

fn probe<const TOGETHER: bool>(model: &Predictor, docs: &[String]) -> Result<Value> {
    let mut session = model.session()?;
    let mut reader = Pair::<TOGETHER>(&mut session);
    let pass = |reader: &mut Pair<'_, '_, TOGETHER>| -> Result<_> {
        let mut hashes = [Sha256::new(), Sha256::new()];
        for doc in docs {
            reader.read(doc, |part, row| {
                let hash = &mut hashes[usize::from(matches!(part, Part::Embedding))];
                for v in black_box(row) {
                    hash.update(v.to_le_bytes());
                }
                Ok(())
            })?;
        }
        Ok(hashes.map(Digest::finalize))
    };
    let expected = pass(&mut reader)?;
    let capacity = reader.0.buffer_bytes();
    let start = ALLOCATOR.stats();
    let bits = pass(&mut reader)?;
    let counts = ALLOCATOR.stats() - start;
    ensure!(
        counts == Stats::default(),
        "warmed pair allocated: {counts:?}"
    );
    ensure!(expected == bits && capacity == reader.0.buffer_bytes());
    Ok(json!({
        "buffer_bytes":capacity, "calls":docs.len(), "events":events(counts),
        "bits_sha256":hex::encode(bits[0]), "embedding_bits_sha256":hex::encode(bits[1])
    }))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let docs = args.input.messages()?;
    let model = Predictor::load(&args.input.model)?;
    controls(&docs)?;
    if args.pair {
        let separate = probe::<false>(&model, &docs)?;
        let together = probe::<true>(&model, &docs)?;
        ensure!(separate == together, "answers, capacity or events differ");
        println!(
            "{}",
            json!({
                "content_sha256":model.content_sha256(), "separate":separate, "together":together
            })
        );
        return Ok(());
    }
    let mut session = model.session()?;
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
