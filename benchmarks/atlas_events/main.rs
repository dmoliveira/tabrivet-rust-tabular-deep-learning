//! Private pipe protocol with evaluate.py: native-endian u32 header, pairs, seeds.
mod history;
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::time::Instant;
use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};

fn distribution(mut ns: Vec<u64>) -> Value {
    ns.sort_unstable();
    let p = |q: usize| ns[(ns.len() * q).div_ceil(100) - 1];
    json!({"n":ns.len(), "p50":p(50), "p95":p(95), "p99":p(99), "sum":ns.iter().sum::<u64>()})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let clocks = match args.as_slice() {
        [] => false,
        [flag] if flag == "--clocks" => true,
        [flag] if flag == "--recent" || flag == "--next" => {
            return Ok(history::run(flag == "--next")?);
        }
        _ => return Err("expected no arguments, --clocks, --recent or --next".into()),
    };
    let mut input = io::stdin().lock();
    let mut word = || {
        let mut b = [0; 4];
        input.read_exact(&mut b).unwrap();
        u32::from_ne_bytes(b) as usize
    };
    let (users, items, k, n, requests) = (word(), word(), word(), word(), word());
    let pairs: Vec<_> = (0..n).map(|_| (word(), word())).collect();
    let seeds: Vec<_> = (0..requests).map(|_| word()).collect();
    let mut pop_build = Vec::new();
    let mut native_build = Vec::new();
    let mut model = None;
    for _ in 0..5 {
        drop(model.take());
        let start = Instant::now();
        let mut rows = vec![Vec::new(); items];
        for &(i, u) in &pairs {
            rows[i].push(u);
        }
        for row in &mut rows {
            row.sort_unstable();
            row.dedup();
        }
        let mut pop: Vec<_> = (0..items).collect();
        pop.sort_unstable_by_key(|&i| (std::cmp::Reverse(rows[i].len()), i));
        let top = pop[..k].to_vec();
        drop(pop);
        pop_build.push(start.elapsed().as_nanos() as u64);

        let matrix = CsrMatrix::from_sorted_rows(
            users,
            rows.into_iter().map(|r| r.into_iter().map(|u| (u, 1.))),
        )?;
        let index = SparseCosineIndex::new(matrix)?;
        let bytes = index.inverted_bytes()?;
        let (index, matrix) = index.into_inverted_with_items(bytes)?;
        native_build.push(start.elapsed().as_nanos() as u64);
        model = Some((index, matrix.unwrap(), top));
    }
    let (index, matrix, top) = model.unwrap();
    let scratch = index.session_bytes(k)?;
    let mut session = index.session(k, scratch)?;
    session.set_positive_only(true);
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut pop_ns = Vec::new();
    let mut native_ns = Vec::new();
    let mut search_ns = Vec::new();
    let mut result = Vec::with_capacity(k);
    for seed in seeds {
        let start = Instant::now();
        result.clear();
        result.extend_from_slice(&top);
        std::hint::black_box(&result);
        pop_ns.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        result.clear();
        if seed < items {
            let hits = session.search(matrix.row(seed)?)?;
            result.extend(hits.iter().map(|&(i, _)| i));
            for &i in &top {
                if result.len() == k {
                    break;
                }
                if !result.contains(&i) {
                    result.push(i);
                }
            }
        } else {
            result.extend_from_slice(&top);
        }
        std::hint::black_box(&result);
        let ns = start.elapsed().as_nanos() as u64;
        native_ns.push(ns);
        if seed < items {
            search_ns.push(ns);
        }
        for &i in &result {
            output.write_all(&(i as u32).to_ne_bytes())?;
        }
    }
    for &i in &top {
        output.write_all(&(i as u32).to_ne_bytes())?;
    }
    if clocks {
        history::write_times(&mut output, &native_ns)?;
    }
    let (offsets, entries) = matrix.csr_parts();
    let summary = json!({
        "pop_build_ns":distribution(pop_build), "native_build_ns":distribution(native_build),
        "pop_request_ns":distribution(pop_ns), "native_request_ns":distribution(native_ns),
        "known_seed_request_ns":distribution(search_ns), "distinct_pairs":entries.len(),
        "pop_bytes":size_of_val(top.as_slice()), "index_bytes":index.storage_bytes(),
        "csr_bytes":size_of_val(offsets)+size_of_val(entries), "session_bytes":scratch,
        "worker_peak_rss_bytes":proc_memstat::snapshot().peak_rss
    });
    writeln!(output, "{summary}")?;
    Ok(())
}
