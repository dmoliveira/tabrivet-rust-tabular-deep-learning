//! Outer-clock throughput and per-call histograms run in separate processes.
mod call_clock;
mod messages;

use anyhow::{Result, ensure};
use call_clock::ns;
use clap::{Parser, ValueEnum};
use messages::{Input, Reader};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{hint::black_box, io, time::Instant};
use tabrivet::{ProcessMemory, matrix::classifier::Output, text::Predictor};

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Owned,
    Session,
    Csr,
}

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: Input,
    mode: Mode,
    passes: usize,
    #[arg(long)]
    histogram: bool,
}

/// Reproduce the study's probability CSV in a streaming hash sink.
#[derive(Default)]
struct Sink(Sha256);

impl io::Write for Sink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Fingerprint {
    bits: Sha256,
    csv: csv::Writer<Sink>,
    rows: usize,
}

impl Fingerprint {
    fn new(model: &Predictor) -> Result<Self> {
        let mut csv = csv::Writer::from_writer(Sink::default());
        csv.write_record(model.labels())?;
        Ok(Self {
            bits: Sha256::new(),
            csv,
            rows: 0,
        })
    }
    fn add(&mut self, row: &[f32]) -> Result<()> {
        self.csv.serialize(row)?;
        for p in row {
            self.bits.update(p.to_le_bytes());
        }
        self.rows += 1;
        Ok(())
    }
    fn finish(mut self, model: &Predictor) -> Result<Value> {
        self.csv.flush()?;
        let csv = self.csv.into_inner().map_err(|e| e.into_error())?.0;
        Ok(json!({
            "rows": self.rows, "content_sha256": model.content_sha256(),
            "labels": model.labels(), "features": model.vocabulary().terms().len(),
            "probabilities_sha256": hex::encode(csv.finalize()),
            "bits_sha256": hex::encode(self.bits.finalize())
        }))
    }
}

fn consume(p: &[f32]) {
    black_box(p);
}

fn measure(
    reader: &mut impl Reader,
    model: &Predictor,
    docs: &[String],
    args: &Args,
) -> Result<Value> {
    let start = Instant::now();
    reader.read(&docs[0], consume)?;
    let first_ns = ns(start);
    let mut fingerprint = Fingerprint::new(model)?;
    for doc in docs {
        reader.read(doc, |p| fingerprint.add(p))??;
    }
    let output = fingerprint.finish(model)?;
    let mut result = call_clock::measure(docs, args.passes, args.histogram, |doc| {
        reader.read(doc, consume)
    })?;
    result["output"] = output;
    result["first_ns"] = first_ns.into();
    Ok(result)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let docs = args.input.messages()?;
    ensure!((1..=1_000_000 / docs.len()).contains(&args.passes));
    let start = Instant::now();
    let model = Predictor::load(&args.input.model)?;
    let load_ns = ns(start);
    let mut result = match args.mode {
        Mode::Csr => {
            ensure!(!args.histogram && args.passes == 1);
            let mut fingerprint = Fingerprint::new(&model)?;
            let x = model.vocabulary().transform(&docs, 32 << 20)?;
            model
                .classifier()
                .stream(&x, Output::Probabilities, 8 << 20, |_, p| {
                    fingerprint.add(p)
                })?;
            json!({"output": fingerprint.finish(&model)?, "active": x.summary().nonzero})
        }
        Mode::Owned => measure(&mut &model, &model, &docs, &args)?,
        Mode::Session => {
            let start = Instant::now();
            let mut session = model.session()?;
            let setup = ns(start);
            let mut result = measure(&mut session, &model, &docs, &args)?;
            result["setup_ns"] = setup.into();
            result["buffer_bytes"] = session.buffer_bytes().into();
            result
        }
    };
    result["load_ns"] = load_ns.into();
    result["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    println!("{result}");
    Ok(())
}
