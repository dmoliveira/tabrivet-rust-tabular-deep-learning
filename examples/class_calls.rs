//! One API per process. Preflight compares against complete distributions;
//! measurements verify the ranked CSV without retaining a second answer set.
//! See benchmarks/class-speed-protocol.md.
#[path = "../benchmarks/native/call_clock.rs"]
mod clock;
#[path = "../benchmarks/native/class_session/inputs.rs"]
mod inputs;

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use inputs::{Fixture, Request, digest};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs::File, hint::black_box, io, time::Instant};
use tabrivet::{ClassScore, ClassSession};

#[derive(Clone, Copy, ValueEnum)]
enum Route {
    Row,
    Rows,
    Dense,
    Csr,
}

#[derive(Clone, Copy, ValueEnum)]
enum Api {
    Owned,
    Session,
}

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    data: inputs::Args,
    route: Route,
    /// Batch cap, 1 for direct rows.
    batch: usize,
    api: Api,
    passes: usize,
    /// Measure calls individually instead of using the throughput clock.
    #[arg(long, conflicts_with = "verify_only")]
    histogram: bool,
}

#[derive(Default)]
struct Hash(Sha256);

impl io::Write for Hash {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Hash {
    fn finish(self) -> String {
        hex::encode(self.0.finalize())
    }
}

fn executable() -> Result<String> {
    let mut hash = Hash::default();
    io::copy(&mut File::open(env::current_exe()?)?, &mut hash)?;
    Ok(hash.finish())
}

impl Args {
    fn prepare<'a>(&self, f: &'a Fixture<'_>) -> Result<Vec<Request<'a>>> {
        ensure!(
            matches!(self.batch, 1 | 32 | 512)
                && (!matches!(self.route, Route::Row) || self.batch == 1)
                && (1..=1_000_000 / f.rows.len().div_ceil(self.batch)).contains(&self.passes),
            "invalid request"
        );
        f.rows
            .chunks(self.batch)
            .map(|r| {
                Ok(match self.route {
                    Route::Row => Request::Row(r[0]),
                    Route::Rows => Request::Rows(r),
                    Route::Dense => Request::Dense(f.encoder.transform_batch(r)?),
                    Route::Csr => Request::Csr(f.encoder.transform_sparse(r, 1 << 20)?),
                })
            })
            .collect()
    }
}

// Bound verification scratch even for the largest file. Use the same
// row-major digest for all four routes and for every batch cap.
fn fitted(f: &Fixture<'_>, requests: &[Request<'_>], batch: usize) -> Result<String> {
    let mut hash = Sha256::new();
    let mut index = 0;
    for rows in f.rows.chunks(512) {
        let x = f.encoder.transform_batch(rows)?;
        for row in x.rows() {
            let j = index % batch;
            match &requests[index / batch] {
                Request::Dense(m) => ensure!(m.row(j)? == row, "different dense row"),
                Request::Csr(m) => {
                    let expected = row
                        .iter()
                        .enumerate()
                        .filter(|&(_, v)| *v != 0.)
                        .map(|(col, v)| (col as u32, *v));
                    ensure!(
                        m.shape().1 == row.len() && m.row(j)?.iter().copied().eq(expected),
                        "different sparse row"
                    );
                }
                Request::Row(_) | Request::Rows(_) => {}
            }
            for &v in row {
                hash.update(if v == 0. { 0_f32 } else { v }.to_le_bytes());
            }
            index += 1;
        }
    }
    ensure!(index == f.rows.len());
    Ok(hex::encode(hash.finalize()))
}

fn visit(
    request: &Request<'_>,
    f: &Fixture<'_>,
    session: Option<&mut ClassSession<'_>>,
    emit: impl FnMut(usize, &[ClassScore]) -> Result<()>,
) -> Result<()> {
    match session {
        Some(s) => request.borrowed(s, emit),
        None => request.owned(&f.service, f.k, emit),
    }
}

fn same(a: &[ClassScore], b: &[ClassScore]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.class == b.class && a.probability.to_bits() == b.probability.to_bits())
}

fn check_pass(
    f: &Fixture<'_>,
    requests: &[Request<'_>],
    batch: usize,
    session: &mut Option<ClassSession<'_>>,
    first: Option<&[ClassScore]>,
) -> Result<String> {
    let mut writer = inputs::ranked_csv(Hash::default(), f.k)?;
    for (j, request) in requests.iter().enumerate() {
        let start = j * batch;
        let n = batch.min(f.rows.len() - start);
        let mut seen = 0;
        visit(request, f, session.as_mut(), |i, list| {
            ensure!(i == seen && i < n && list.len() == f.k, "wrong delivery");
            let pos = (start + i) * f.k;
            if let Some(answer) = first {
                if j == 0 {
                    ensure!(same(list, &answer[pos..pos + f.k]), "first call changed");
                }
            } else {
                ensure!(
                    same(list, &f.expected[pos..pos + f.k]),
                    "wrong list on row {}",
                    start + i
                );
            }
            writer.serialize(list)?;
            seen += 1;
            Ok(())
        })?;
        ensure!(seen == n, "incomplete request");
    }
    let hash = writer.into_inner().map_err(|e| e.into_error())?.finish();
    if first.is_none() {
        ensure!(f.identity["top_sha256"] == hash, "different ranked CSV");
    }
    Ok(hash)
}

fn run(args: &Args, f: Fixture<'_>, load: Option<Instant>) -> Result<Value> {
    let requests = args.prepare(&f)?;
    let load_ns = load.map(clock::ns);
    let mut setup_ns = None;
    let mut session = match args.api {
        Api::Owned => None,
        Api::Session => {
            let start = load.map(|_| Instant::now());
            let session = f.service.session(f.k)?;
            setup_ns = start.map(clock::ns);
            ensure!(session.packed_weight_bytes() == 0);
            Some(session)
        }
    };
    let buffer_bytes = session.as_ref().map(ClassSession::buffer_bytes);
    let mut first_ns = None;
    let mut first = None;
    if load.is_some() {
        let n = f.rows.len().min(args.batch);
        let mut sink = Vec::with_capacity(n * f.k);
        let start = Instant::now();
        visit(black_box(&requests[0]), &f, session.as_mut(), |i, list| {
            ensure!(sink.len() == i * f.k && list.len() == f.k && i < n);
            sink.extend_from_slice(list);
            Ok(())
        })?;
        first_ns = Some(clock::ns(start));
        ensure!(sink.len() == n * f.k);
        first = Some(sink);
    }
    let matrix = fitted(&f, &requests, args.batch)?;
    let ranked = check_pass(&f, &requests, args.batch, &mut session, first.as_deref())?;
    drop(first);
    let mut input = f.identity.clone();
    let full = input
        .as_object_mut()
        .context("missing identity")?
        .remove("full_sha256");
    input["top_sha256"] = ranked.into();
    let output = json!({
        "worker_sha256":executable()?, "source_sha256":digest(include_bytes!("class_calls.rs")),
        "inputs_sha256":digest(include_bytes!("../benchmarks/native/class_session/inputs.rs")),
        "input":input, "fitted_sha256":matrix, "api":args.api.to_possible_value().unwrap().get_name(),
        "route":args.route.to_possible_value().unwrap().get_name(),"batch":args.batch,
        "calls_per_pass":requests.len(),"passes":args.passes,"buffer_bytes":buffer_bytes,
    });
    if args.data.verify_only {
        return Ok(json!({"output":output,"full_sha256":full.context("missing reference")?}));
    }
    let mut times = clock::measure(&requests, args.passes, args.histogram, |request| {
        visit(black_box(request), &f, session.as_mut(), |_, list| {
            black_box(list);
            Ok(())
        })
    })?;
    ensure!(session.as_ref().map(ClassSession::buffer_bytes) == buffer_bytes);
    times["output"] = output;
    times["load_ns"] = load_ns.into();
    times["setup_ns"] = setup_ns.into();
    times["first_ns"] = first_ns.into();
    times["buffer_bytes"] = buffer_bytes.into();
    Ok(times)
}

fn main() -> Result<()> {
    ensure!(
        usize::BITS == 64 && !cfg!(feature = "train") && !cfg!(debug_assertions),
        "use a 64-bit --release --no-default-features build"
    );
    ensure!(
        env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"),
        "set RAYON_NUM_THREADS=1"
    );
    let args = Args::parse();
    let start = (!args.data.verify_only).then(Instant::now);
    let report = args
        .data
        .with_fixture(args.data.verify_only, |f| run(&args, f, start))?;
    println!("{report}");
    Ok(())
}
