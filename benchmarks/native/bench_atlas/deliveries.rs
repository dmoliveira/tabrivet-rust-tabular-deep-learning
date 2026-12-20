//! Query at purchase, observe at delivery. Tied deliveries are never visible.
use anyhow::{Result, ensure};
use clap::Parser;
use serde::Deserialize;
use serde_json::json;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
};
use tabrivet::features::PriorEvents;

#[derive(Parser)]
struct Args {
    input: PathBuf,
    output: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Event {
    time: u64,
    seller: u32,
    route: u32,
    area: u32,
    /// Absent for queries, elapsed calendar days for completed deliveries.
    days: Option<u32>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut input = csv::Reader::from_path(args.input)?;
    let mut output = BufWriter::new(File::create_new(args.output)?);
    let mut history = [(); 3].map(|_| PriorEvents::new(100_000));
    let (mut purchases, mut deliveries, mut last) = (0_u64, 0_u64, 0);
    for event in input.deserialize::<Event>() {
        let event = event?;
        ensure!(event.time >= last, "unsorted purchase or delivery");
        last = event.time;
        let keys = [event.seller, event.route, event.area];
        if let Some(days) = event.days {
            for (stream, key) in history.iter_mut().zip(keys) {
                stream.observe(key, last, f64::from(days))?;
            }
            deliveries += 1;
        } else {
            for (stream, key) in history.iter().zip(keys) {
                let (count, mean) = stream
                    .before(&key, last)?
                    .map_or((0, f64::NAN), |s| (s.count, s.mean));
                output.write_all(&(count as f64).to_le_bytes())?;
                output.write_all(&mean.to_le_bytes())?;
            }
            purchases += 1;
        }
    }
    ensure!(purchases > 0 && deliveries > 0, "missing event type");
    output.flush()?;
    println!(
        "{}",
        json!({"purchases": purchases, "deliveries": deliveries, "keys": history.each_ref().map(PriorEvents::len),
            "peak_rss_bytes": proc_memstat::snapshot().peak_rss})
    );
    Ok(())
}
