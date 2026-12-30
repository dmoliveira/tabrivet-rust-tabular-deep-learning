//! Compare generated gap-aware pairs with a manual loop, one process per chunk size.
use anyhow::{Result, ensure};
use std::{hint::black_box, time::Instant};
use tabrivet::{ProcessMemory, features::GapWindows};

const ROWS: usize = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Summary {
    pairs: u64,
    checksum: u64,
}

fn event(row: usize) -> (u64, u64, Option<u8>) {
    let session = row / 10_000;
    let offset = row % 10_000;
    let tick = offset + offset / 997;
    let value = (!row.is_multiple_of(97)).then_some((row % 251) as u8);
    (session as u64, tick as u64, value)
}

fn manual(chunk: usize) -> Result<Summary> {
    let mut previous = None::<(u64, u64, u8)>;
    let mut previous_key = None::<(u64, u64)>;
    let mut result = Summary {
        pairs: 0,
        checksum: 0,
    };
    for start in (0..ROWS).step_by(chunk) {
        for row in start..start.saturating_add(chunk).min(ROWS) {
            let (session, tick, value) = event(row);
            if let Some(last) = previous_key {
                ensure!((session, tick) > last, "event keys must increase");
            }
            previous_key = Some((session, tick));
            if let Some(value) = value {
                if let Some((last_session, last_tick, last_value)) = previous
                    && session == last_session
                    && last_tick.checked_add(1) == Some(tick)
                {
                    result.pairs += 1;
                    result.checksum += u64::from(last_value) * 256 + u64::from(value);
                }
                previous = Some((session, tick, value));
            } else {
                previous = None;
            }
        }
    }
    Ok(result)
}

fn streamed(chunk: usize) -> Result<Summary> {
    let budget = GapWindows::<u64, u8>::bytes(2)?;
    let mut stream = GapWindows::new(2, budget)?;
    let mut result = Summary {
        pairs: 0,
        checksum: 0,
    };
    for start in (0..ROWS).step_by(chunk) {
        stream.extend(
            (start..start.saturating_add(chunk).min(ROWS)).map(event),
            |mut window| {
                let first = *window.next().expect("a complete pair");
                let second = *window.next().expect("a complete pair");
                result.pairs += 1;
                result.checksum += u64::from(first) * 256 + u64::from(second);
                Ok(())
            },
        )?;
    }
    Ok(result)
}

fn timed(mut f: impl FnMut() -> Result<Summary>) -> Result<(Summary, f64)> {
    let start = Instant::now();
    let value = black_box(f()?);
    Ok((value, start.elapsed().as_secs_f64() * 1000.))
}

fn main() -> Result<()> {
    let chunk: usize = std::env::args().nth(1).unwrap_or_default().parse()?;
    ensure!(
        [1, 17, 4096].contains(&chunk),
        "choose chunk size 1, 17 or 4096"
    );
    let carried_value_bytes = GapWindows::<u64, u8>::bytes(2)?;
    let inline_state_bytes = size_of::<GapWindows<u64, u8>>();
    let mut manual_ms = Vec::new();
    let mut streamed_ms = Vec::new();
    let mut summary = None;
    for round in 0_usize..=6 {
        let ((first, a), (second, b)) = if round.is_multiple_of(2) {
            (timed(|| manual(chunk))?, timed(|| streamed(chunk))?)
        } else {
            (timed(|| streamed(chunk))?, timed(|| manual(chunk))?)
        };
        ensure!(first == second, "manual and streamed pair summaries differ");
        summary = Some(first);
        if round > 0 {
            let (m, s) = if round.is_multiple_of(2) {
                (a, b)
            } else {
                (b, a)
            };
            manual_ms.push(m);
            streamed_ms.push(s);
        }
    }
    let summary = summary.expect("at least one round");
    println!(
        "{}",
        serde_json::json!({
            "rows":ROWS,"chunk":chunk,"pairs":summary.pairs,"checksum":summary.checksum,
            "threads":1,"warmup_pairs":1,"manual_ms":manual_ms,"streamed_ms":streamed_ms,
            "carried_value_bytes":carried_value_bytes,"inline_state_bytes":inline_state_bytes,
            "logical_state_bytes":inline_state_bytes + carried_value_bytes,
            "generation_in_timing":true,"manual_validates_order":true,
            "whole_process_memory":ProcessMemory::capture()
        })
    );
    Ok(())
}
