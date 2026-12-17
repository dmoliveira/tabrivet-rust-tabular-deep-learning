//! One warmed pass per public shared-model route. The protocol pins the
//! original CPU answers; a reproduction can also compare fresh local fits.
mod allocations;
#[path = "shared/answers.rs"]
mod answers;
#[path = "shared/inputs.rs"]
mod inputs;

use allocations::{ALLOCATOR, controls, events};
use answers::Expected;
use anyhow::{Result, ensure};
use clap::Parser;
use inputs::{Data, PLAN, Request, digest};
use serde_json::{Value, json};
use std::{env, fs, hint::black_box, path::PathBuf};
use tabrivet::{ProcessMemory, TemperatureScaled};

#[derive(Parser)]
struct Args {
    /// Folder with validation.csv, shared/best.safetensors and (for
    /// classifiers) shared/temperature.json.
    dir: PathBuf,
    /// Also require the exact model, temperature and answers in the protocol.
    #[arg(long)]
    pinned: bool,
}

struct Pass<'a> {
    data: &'a Data,
    scaled: Option<&'a TemperatureScaled<'a>>,
    k: usize,
    rows: usize,
    expected: Expected<'a>,
}

impl Pass<'_> {
    fn measure(&self, route: &str, batch: usize, inputs: &[Request<'_>]) -> Result<Value> {
        ensure!(inputs.len() == self.rows.div_ceil(batch));
        let score =
            |request: &Request<'_>| black_box(request).score(&self.data.model, self.scaled, self.k);
        let check = |i: usize, answer: &_| {
            let start = i * batch;
            self.expected
                .check(answer, start, batch.min(self.rows - start))
        };
        for (i, request) in inputs.iter().enumerate() {
            check(i, &score(request)?)?;
        }
        let mut max_answer_bytes = 0;
        let start = ALLOCATOR.stats();
        for (i, request) in inputs.iter().enumerate() {
            let before = ALLOCATOR.stats();
            let answer = black_box(score(request)?);
            let built = ALLOCATOR.stats();
            check(i, &answer)?;
            ensure!(
                ALLOCATOR.stats() == built,
                "verification changed the counters"
            );
            drop(black_box(answer));
            let end = ALLOCATOR.stats();
            let released = end - built;
            let all = end - before;
            ensure!(
                released.allocations == 0
                    && released.reallocations == 0
                    && all.bytes_allocated == all.bytes_deallocated
                    && all.allocations == all.deallocations,
                "unbalanced {route} call {i}"
            );
            max_answer_bytes = max_answer_bytes.max(released.bytes_deallocated);
        }
        let totals = ALLOCATOR.stats() - start;
        Ok(json!({
            "scaled":self.scaled.is_some(), "k":self.k, "route":route, "batch":batch,
            "calls":inputs.len(), "csv_sha256":self.expected.csv_sha256,
            "events":events(totals), "max_answer_bytes":max_answer_bytes,
        }))
    }
}

fn run(data: &Data) -> Result<Vec<Value>> {
    let rows = data.rows();
    controls(&rows)?;
    let model = &data.model;
    let raw = model.predict_mixed_batch(&rows)?;
    let mut cases = Vec::new();
    for t in [None]
        .into_iter()
        .chain(data.temperature.as_ref().map(Some))
    {
        let view = t.map(|t| model.temperature_scaled(t)).transpose()?;
        let adjusted = view.as_ref().map(|v| v.predict_batch(&rows)).transpose()?;
        let served = adjusted.as_deref().unwrap_or(&raw);
        ensure!(rows.len() == served.len());
        for k in [0].into_iter().chain((data.k > 0).then_some(data.k)) {
            let expected = Expected::new(&raw, served, k)?;
            data.check_output(view.is_some(), k, &expected.csv_sha256)?;
            let pass = Pass {
                data,
                scaled: view.as_ref(),
                k,
                rows: rows.len(),
                expected,
            };
            let single: Vec<_> = rows.iter().copied().map(Request::Row).collect();
            cases.push(pass.measure("row", 1, &single)?);
            for batch in [1, 32] {
                let inputs: Vec<_> = rows.chunks(batch).map(Request::Rows).collect();
                cases.push(pass.measure("rows", batch, &inputs)?);
                if k == 0 {
                    let dense = rows
                        .chunks(batch)
                        .map(|b| model.transform_batch(b).map(Request::Dense))
                        .collect::<Result<Vec<_>>>()?;
                    cases.push(pass.measure("dense", batch, &dense)?);
                }
                let csr = rows
                    .chunks(batch)
                    .map(|b| model.transform_sparse(b, 1 << 20).map(Request::Csr))
                    .collect::<Result<Vec<_>>>()?;
                cases.push(pass.measure("csr", batch, &csr)?);
            }
        }
    }
    ensure!(cases.len() == if data.k == 0 { 7 } else { 24 });
    Ok(cases)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !cfg!(feature = "torch") && usize::BITS == 64,
        "use a 64-bit native CPU build"
    );
    ensure!(
        env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"),
        "set RAYON_NUM_THREADS=1"
    );
    let data = Data::open(&args.dir, args.pinned)?;
    let cases = run(&data)?;
    let memory = ProcessMemory::capture();
    let report = json!({
        "protocol_sha256":digest(PLAN.as_bytes()),
        "worker_sha256":digest(&fs::read(env::current_exe()?)?),
        "pinned":args.pinned, "input":data.identity, "cases":cases, "memory":memory,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
