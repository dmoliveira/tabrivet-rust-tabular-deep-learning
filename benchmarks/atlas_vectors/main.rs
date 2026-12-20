//! stdin: little-endian f32 train then test. stdout: timings then transient ranks.
use std::io::{self, Read, Write};
use std::time::Instant;
use tabrivet::{Embeddings, ranking::CosineIndex};

const BATCH: usize = 8;
const QUERIES: usize = 10_000;
const LIFTED: usize = 140;

fn read_rows(input: &mut impl Read, count: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(count);
    let mut block = [0; 65536];
    while values.len() < count {
        let n = (count - values.len()).min(block.len() / 4);
        input.read_exact(&mut block[..4 * n]).unwrap();
        values.extend(
            block[..4 * n]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        );
    }
    values
}

fn lift(x: &[f32], base: bool) -> [f32; LIFTED] {
    let mut out = [0.; LIFTED];
    out[..128].copy_from_slice(x);
    assert!(x.iter().all(|v| v.fract() == 0. && v.abs() <= 255.));
    if !base {
        out[128] = -512.;
        return out;
    }
    let s: u64 = x.iter().map(|&v| (v * v) as u64).sum();
    out[128] = s as f32 / 1024.;
    // All squared partial sums have at most 41 significant bits in f64.
    let mut slack = (1u64 << 40).checked_sub((s << 20) + s * s).unwrap();
    for pad in &mut out[129..] {
        let root = slack.isqrt();
        *pad = root as f32 / 1024.;
        slack -= root * root;
    }
    assert_eq!(slack, 0);
    out
}

fn main() {
    let (rows, d) = match std::env::args().nth(1).as_deref() {
        Some("sift") => (1_000_000, 128),
        Some("glove") => (1_183_514, 100),
        _ => panic!("expected sift or glove"),
    };
    let mut input = io::stdin().lock();
    let base = read_rows(&mut input, rows * d);
    let queries = read_rows(&mut input, QUERIES * d);
    let start = Instant::now();
    let catalog = if d == 128 {
        Embeddings::from_flat(
            LIFTED,
            base.chunks_exact(d).flat_map(|x| lift(x, true)).collect(),
        )
        .unwrap()
    } else {
        Embeddings::from_flat(d, base).unwrap()
    };
    let index = CosineIndex::from_embeddings(catalog).unwrap();
    let build = start.elapsed().as_secs_f64();
    let search = |batch: &[f32]| {
        let q = if d == 128 {
            Embeddings::from_flat(
                LIFTED,
                batch.chunks_exact(d).flat_map(|x| lift(x, false)).collect(),
            )
        } else {
            Embeddings::from_flat(d, batch.to_vec())
        };
        index.search_batch(&q.unwrap(), 10, 4096).unwrap()
    };
    let tie = CosineIndex::new([[1., 0.]; 11]).unwrap();
    let q = Embeddings::from_flat(2, [1., 0.].repeat(BATCH)).unwrap();
    for hits in tie.search_batch(&q, 10, 4096).unwrap() {
        assert!(hits.iter().map(|h| h.0).eq(0..10));
    }
    let gate = std::sync::Barrier::new(3);
    let (wall, results) = std::thread::scope(|scope| {
        let jobs: Vec<_> = queries
            .chunks_exact(QUERIES * d / 2)
            .map(|half| {
                let gate = &gate;
                let search = &search;
                scope.spawn(move || {
                    let n = BATCH * d;
                    drop(search(&half[..n]));
                    gate.wait();
                    gate.wait();
                    half.chunks_exact(n)
                        .map(|batch| {
                            let start = Instant::now();
                            let hits = search(batch);
                            (start.elapsed().as_nanos(), hits)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        gate.wait();
        let start = Instant::now();
        gate.wait();
        let results = jobs
            .into_iter()
            .flat_map(|j| j.join().unwrap())
            .collect::<Vec<_>>();
        (start.elapsed().as_secs_f64(), results)
    });
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "{build} {} {wall}", index.storage_bytes()).unwrap();
    for (ns, lists) in results {
        write!(out, "{ns}").unwrap();
        for (id, _) in lists.into_iter().flatten() {
            write!(out, " {id}").unwrap();
        }
        writeln!(out).unwrap();
    }
}
