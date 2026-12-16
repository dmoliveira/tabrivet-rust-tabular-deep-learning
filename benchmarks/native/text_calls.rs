//! Outer-clock throughput and per-call histograms run in separate processes.
mod call_clock;
mod csr_hash;
mod messages;

use anyhow::{Result, ensure};
use call_clock::ns;
use clap::{Parser, ValueEnum};
use messages::{Input, Pair, Part, Reader};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs::File, hint::black_box, io, time::Instant};
use tabrivet::{
    ProcessMemory,
    matrix::classifier::Output,
    text::{Export, Predictor},
};

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Owned,
    Session,
    Csr,
    Separate,
    Together,
    CsrPair,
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
    vectors: Sha256,
    vector_rows: usize,
    width: usize,
    csv: csv::Writer<Sink>,
    rows: usize,
}

impl Fingerprint {
    fn new(model: &Predictor) -> Result<Self> {
        let mut csv = csv::Writer::from_writer(Sink::default());
        csv.write_record(model.labels())?;
        Ok(Self {
            bits: Sha256::new(),
            vectors: Sha256::new(),
            vector_rows: 0,
            width: model.classifier().shape().embedding_width(),
            csv,
            rows: 0,
        })
    }
    fn add(&mut self, part: Part, row: &[f32]) -> Result<()> {
        let hash = match part {
            Part::Probabilities => {
                self.csv.serialize(row)?;
                self.rows += 1;
                &mut self.bits
            }
            Part::Embedding => {
                ensure!(row.len() == self.width);
                self.vector_rows += 1;
                &mut self.vectors
            }
        };
        for p in row {
            hash.update(p.to_le_bytes());
        }
        Ok(())
    }
    fn finish(mut self, model: &Predictor) -> Result<Value> {
        self.csv.flush()?;
        let csv = self.csv.into_inner().map_err(|e| e.into_error())?.0;
        let mut output = json!({
            "rows": self.rows, "content_sha256": model.content_sha256(),
            "labels": model.labels(), "features": model.vocabulary().terms().len(),
            "probabilities_sha256": hex::encode(csv.finalize()),
            "bits_sha256": hex::encode(self.bits.finalize())
        });
        if self.vector_rows != 0 {
            ensure!(self.vector_rows == self.rows);
            output["embedding_bits_sha256"] = hex::encode(self.vectors.finalize()).into();
            output["embedding_width"] = self.width.into();
        }
        Ok(output)
    }
}

fn consume(_: Part, p: &[f32]) -> Result<()> {
    black_box(p);
    Ok(())
}

/// Only in the untimed CSR process. Compare headers as well as data,
/// deliberately changing batch boundaries between the three exports.
fn exports(model: &Predictor, input: &Input, rows: usize) -> Result<Vec<String>> {
    let dir = tempfile::tempdir()?;
    let mut hashes = Vec::new();
    let mut files = Vec::new();
    for (mode, batch) in [
        (Export::Probabilities, 128),
        (Export::Embeddings, 127),
        (Export::ProbabilitiesAndEmbeddings, 251),
    ] {
        let path = dir.path().join(format!("{batch}.csv"));
        model.export_csv(&input.csv, &input.column, &path, batch, mode)?;
        let mut sink = Sink::default();
        io::copy(&mut File::open(&path)?, &mut sink)?;
        hashes.push(hex::encode(sink.0.finalize()));
        files.push(
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_path(path)?
                .into_byte_records(),
        );
    }
    for _ in 0..=rows {
        let [p, v, both] = std::array::from_fn(|i| files[i].next().transpose());
        let (Some(p), Some(v), Some(both)) = (p?, v?, both?) else {
            anyhow::bail!("short text export")
        };
        ensure!(p.iter().chain(&v).eq(&both), "different combined columns");
    }
    ensure!(
        files.iter_mut().all(|f| f.next().is_none()),
        "extra text export rows"
    );
    Ok(hashes)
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
        reader.read(doc, |part, p| fingerprint.add(part, p))?;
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
        Mode::Csr | Mode::CsrPair => {
            ensure!(!args.histogram && args.passes == 1);
            let mut fingerprint = Fingerprint::new(&model)?;
            let x = model.vocabulary().transform(&docs, 32 << 20)?;
            model
                .classifier()
                .stream(&x, Output::Probabilities, 8 << 20, |_, p| {
                    fingerprint.add(Part::Probabilities, p)
                })?;
            let mut result = json!({"active": x.summary().nonzero});
            if matches!(args.mode, Mode::CsrPair) {
                model
                    .classifier()
                    .stream(&x, Output::Embedding, 8 << 20, |_, v| {
                        fingerprint.add(Part::Embedding, v)
                    })?;
                result["csr_sha256"] = csr_hash::fingerprint(&x)?.into();
                result["exports_sha256"] = exports(&model, &args.input, docs.len())?.into();
            }
            result["output"] = fingerprint.finish(&model)?;
            result
        }
        Mode::Owned => measure(&mut &model, &model, &docs, &args)?,
        mode @ (Mode::Session | Mode::Separate | Mode::Together) => {
            let start = Instant::now();
            let mut session = model.session()?;
            let setup = ns(start);
            let mut result = match mode {
                Mode::Separate => measure(&mut Pair::<false>(&mut session), &model, &docs, &args)?,
                Mode::Together => measure(&mut Pair::<true>(&mut session), &model, &docs, &args)?,
                _ => measure(&mut session, &model, &docs, &args)?,
            };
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
