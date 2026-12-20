//! IEEE-CIS history adapter. The input stream contains no targets.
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
    mills: u64,
    card: u32,
    address: Option<u32>,
    anchor: Option<i64>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut input = csv::Reader::from_path(args.input)?;
    let mut output = BufWriter::new(File::create_new(args.output)?);
    const LIMIT: usize = 600_000;
    let mut cards = PriorEvents::new(LIMIT);
    let mut pairs = PriorEvents::new(LIMIT);
    let mut amounts = PriorEvents::new(LIMIT);
    let mut anchors = PriorEvents::new(LIMIT);
    let mut rows = 0;
    for event in input.deserialize::<Event>() {
        let event = event?;
        let at = event.time;
        let value = event.mills as f64;
        let pair = (event.card, event.address);
        let histories = [
            cards.observe(event.card, at, value)?,
            pairs.observe(pair, at, value)?,
            amounts.observe((pair, event.mills), at, value)?,
            match event.anchor {
                Some(key) => anchors.observe((pair, key), at, value)?,
                None => None,
            },
        ];
        for prior in histories {
            let fields = match prior {
                Some(s) => [s.count as f64, s.elapsed as f64, s.mean],
                None => [0., f64::NAN, f64::NAN],
            };
            for x in fields {
                output.write_all(&x.to_le_bytes())?;
            }
        }
        rows += 1;
    }
    ensure!(rows > 0, "empty event stream");
    output.flush()?;
    println!(
        "{}",
        json!({"rows":rows,"keys":[cards.len(),pairs.len(),amounts.len(),anchors.len()],
            "peak_rss_bytes":proc_memstat::snapshot().peak_rss})
    );
    Ok(())
}
