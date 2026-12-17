//! One process per fixture, both APIs in the same inference-only worker.
mod allocations;
#[path = "class_session/inputs.rs"]
mod inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Result, ensure};
use clap::Parser;
use inputs::{Args, Fixture, PLAN, Request, SHARED, digest};
use serde_json::{Value, json};
use stats_alloc::Stats;
use std::{env, fs, hint::black_box};
use tabrivet::{ClassScore, ClassSession, ProcessMemory};

fn pass(
    fixture: &Fixture<'_>,
    requests: &[Request<'_>],
    batch: usize,
    mut session: Option<&mut ClassSession<'_>>,
) -> Result<Stats> {
    let k = fixture.k;
    let start = ALLOCATOR.stats();
    let mut rows = 0;
    for (index, request) in requests.iter().enumerate() {
        let base = index * batch;
        let end = (base + batch).min(fixture.rows.len());
        let check = |i, list: &[ClassScore]| {
            ensure!(rows < end && i == rows - base && list.len() == k);
            let expected = &fixture.expected[rows * k..(rows + 1) * k];
            ensure!(
                black_box(list)
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.class == b.class
                        && a.probability.to_bits() == b.probability.to_bits()),
                "different result on row {rows}"
            );
            rows += 1;
            Ok(())
        };
        let request = black_box(request);
        match session.as_deref_mut() {
            Some(s) => request.borrowed(s, check)?,
            None => request.owned(&fixture.service, k, check)?,
        }
        ensure!(rows == end, "incomplete batch");
    }
    let totals = ALLOCATOR.stats() - start;
    ensure!(rows == fixture.rows.len());
    ensure!(
        totals.allocations == totals.deallocations
            && totals.bytes_allocated == totals.bytes_deallocated,
        "unbalanced allocator pass"
    );
    Ok(totals)
}

fn compare(
    data: &Fixture<'_>,
    requests: &[Request<'_>],
    route: &str,
    batch: usize,
    verify: bool,
) -> Result<Value> {
    ensure!(requests.len() == data.rows.len().div_ceil(batch));
    let start = ALLOCATOR.stats();
    let mut session = data.service.session(data.k)?;
    let setup = ALLOCATOR.stats() - start;
    let capacity = session.buffer_bytes();
    ensure!(session.packed_weight_bytes() == 0);
    let cold_owned = pass(data, requests, batch, None)?;
    if verify {
        pass(data, requests, batch, Some(&mut session))?;
        return Ok(Value::Null);
    }
    let warm_owned = pass(data, requests, batch, None)?;
    let cold_session = pass(data, requests, batch, Some(&mut session))?;
    let warm_session = pass(data, requests, batch, Some(&mut session))?;
    ensure!(session.buffer_bytes() == capacity, "session grew");
    let before = ALLOCATOR.stats();
    drop(black_box(session));
    let end = ALLOCATOR.stats();
    let release = end - before;
    let all = end - start;
    ensure!(
        release.allocations == 0
            && release.reallocations == 0
            && release.bytes_deallocated == capacity
            && all.allocations == all.deallocations
            && all.bytes_allocated == all.bytes_deallocated,
        "unbalanced session or wrong buffer capacity"
    );
    Ok(json!({
        "route":route, "batch":batch, "calls":requests.len(), "buffer_bytes":capacity,
        "setup":events(setup), "drop":events(release),
        "owned":[events(cold_owned),events(warm_owned)],
        "session":[events(cold_session),events(warm_session)],
    }))
}

fn run(data: Fixture<'_>, args: &Args) -> Result<Value> {
    let rows = &data.rows;
    controls(rows)?;
    let mut cases = Vec::new();
    let mut record = |route, batch, requests: Vec<Request<'_>>| -> Result<()> {
        cases.push(compare(&data, &requests, route, batch, args.verify_only)?);
        Ok(())
    };
    record("row", 1, rows.iter().copied().map(Request::Row).collect())?;
    for batch in [1, 32, 512] {
        record(
            "rows",
            batch,
            rows.chunks(batch).map(Request::Rows).collect(),
        )?;
        record(
            "dense",
            batch,
            rows.chunks(batch)
                .map(|r| data.encoder.transform_batch(r).map(Request::Dense))
                .collect::<Result<_>>()?,
        )?;
        record(
            "csr",
            batch,
            rows.chunks(batch)
                .map(|r| data.encoder.transform_sparse(r, 1 << 20).map(Request::Csr))
                .collect::<Result<_>>()?,
        )?;
    }
    let peak = ProcessMemory::capture().peak_rss_bytes;
    if args.verify_only {
        return Ok(json!({"verified":data.identity, "routes":cases.len()}));
    }
    Ok(json!({
        "worker_sha256":digest(&fs::read(env::current_exe()?)?),
        "plan_sha256":[digest(PLAN.as_bytes()),digest(SHARED.as_bytes())],
        "pinned":args.pinned, "input":data.identity, "inline_bytes":size_of::<ClassSession<'_>>(),
        "cases":cases, "peak_rss_bytes":peak,
    }))
}

fn main() -> Result<()> {
    ensure!(
        !cfg!(feature = "torch") && usize::BITS == 64,
        "use native CPU, 64-bit"
    );
    ensure!(
        env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"),
        "set RAYON_NUM_THREADS=1"
    );
    let args = Args::parse();
    let result = args.with_fixture(true, |data| run(data, &args))?;
    println!("{result}");
    Ok(())
}
