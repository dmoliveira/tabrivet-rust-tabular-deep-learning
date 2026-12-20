//! Private event replay pipe. Only pre-test pairs and prior histories enter this worker.
use anyhow::{Result, ensure};
use serde_json::json;
use std::io::{self, Read, Write};
use std::time::Instant;
use tabrivet::ranking::{NextItems, RecentItems};

const BUDGET: usize = 128 << 20;

fn word(input: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_ne_bytes(bytes))
}

pub(super) fn write_times(out: &mut impl Write, ns: &[u64]) -> io::Result<()> {
    for &t in ns {
        out.write_all(&t.to_ne_bytes())?;
    }
    Ok(())
}

fn fit(users: usize, items: usize, pairs: &[(u32, u32)], k: usize) -> Result<NextItems> {
    // Stable scatter: events arrive chronologically, interleaved across users.
    let mut ends = vec![0usize; users + 1];
    for &(_, u) in pairs {
        ends[u as usize + 1] += 1;
    }
    for u in 1..=users {
        ends[u] += ends[u - 1];
    }
    let mut history = vec![0; pairs.len()];
    for &(item, u) in pairs.iter().rev() {
        let start = &mut ends[u as usize + 1];
        *start -= 1;
        history[*start] = item;
    }
    ends[0] = pairs.len();
    ends.rotate_left(1);
    NextItems::fit(items, &ends, &history, k, BUDGET)
}

pub(super) fn run(successors: bool) -> Result<()> {
    let mut input = io::stdin().lock();
    let (users, items, k, n, requests) = (
        word(&mut input)? as usize,
        word(&mut input)? as usize,
        word(&mut input)? as usize,
        word(&mut input)? as usize,
        word(&mut input)? as usize,
    );
    ensure!((1..=20).contains(&k) && k <= items && items <= 300_000);
    ensure!(users <= 1_500_000 && (1..=250_000).contains(&requests));
    ensure!(n <= 3_000_000 && (n > 0) == successors);
    let mut pairs = Vec::with_capacity(n);
    for _ in 0..n {
        let (item, user) = (word(&mut input)?, word(&mut input)?);
        ensure!((item as usize) < items && (user as usize) < users);
        pairs.push((item, user));
    }
    let mut popular = Vec::with_capacity(k);
    for _ in 0..k {
        let item = word(&mut input)?;
        ensure!((item as usize) < items && !popular.contains(&item));
        popular.push(item);
    }
    let start = Instant::now();
    let mut shelf = RecentItems::new(k)?;
    let next = successors
        .then(|| fit(users, items, &pairs, k))
        .transpose()?;
    let build_ns = start.elapsed().as_nanos() as u64;
    drop(pairs);

    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut times = Vec::with_capacity(requests);
    let mut history = Vec::with_capacity(k);
    for _ in 0..requests {
        let seed = word(&mut input)?;
        let count = word(&mut input)? as usize;
        ensure!(count <= k);
        history.clear();
        for _ in 0..count {
            let item = word(&mut input)?;
            ensure!((item as usize) < items);
            history.push(item);
        }
        let start = Instant::now();
        shelf.set_history(&history);
        let ids = match &next {
            Some(index) => shelf.fill_from([index.after(seed), &popular]),
            None => shelf.fill(&popular),
        };
        times.push(start.elapsed().as_nanos() as u64);
        ensure!(ids.len() == k);
        for &id in ids {
            out.write_all(&id.to_ne_bytes())?;
        }
    }
    ensure!(input.read(&mut [0])? == 0, "extra event requests");
    write_times(&mut out, &times)?;
    let summary = json!({
        "build_ns":build_ns,
        "index_bytes":next.as_ref().map_or(0, NextItems::storage_bytes),
        "fit_bytes":if successors {NextItems::fit_bytes(items,n,k)?} else {0},
        "transitions":next.as_ref().map_or(0, NextItems::transitions),
        "peak_bytes":proc_memstat::snapshot().peak_rss
    });
    writeln!(out, "{summary}")?;
    Ok(())
}
