//! Pipe from native.py: shared training centroids and one CSR test block at a time.
use anyhow::{Result, ensure};
use std::io::{self, Read, Write};
use std::time::Instant;
use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};

const TOPICS: usize = 103;
const TERMS: usize = 47236;

fn word(input: &mut impl Read) -> Result<u32> {
    let mut b = [0; 4];
    input.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn block(input: &mut impl Read, rows: usize) -> Result<CsrMatrix> {
    ensure!(rows <= 8192);
    let mut offsets = Vec::with_capacity(rows + 1);
    for _ in 0..=rows {
        offsets.push(word(input)? as usize);
    }
    ensure!(offsets[rows] <= 8_000_000);
    let mut entries = Vec::with_capacity(offsets[rows]);
    for _ in 0..offsets[rows] {
        entries.push((word(input)?, f32::from_bits(word(input)?)));
    }
    CsrMatrix::from_csr_parts(TERMS, offsets, entries)
}

fn main() -> Result<()> {
    let mut input = io::BufReader::new(io::stdin().lock());
    let mut out = io::BufWriter::new(io::stdout().lock());
    let centers = block(&mut input, TOPICS)?;
    let start = Instant::now();
    // A label absent at fit has a zero centroid. It cannot pass a positive
    // threshold. Keep its output column, but never normalize a zero vector.
    let topics: Vec<_> = centers
        .row_lengths()
        .enumerate()
        .filter_map(|(i, n)| (n != 0).then_some(i))
        .collect();
    let active = CsrMatrix::from_sorted_rows(
        TERMS,
        topics.iter().map(|&t| {
            centers
                .row(t)
                .unwrap()
                .iter()
                .map(|&(j, x)| (j as usize, x))
        }),
    )?;
    let index = SparseCosineIndex::new(active)?.into_inverted(2 << 20)?;
    let build = start.elapsed().as_nanos();
    let budget = index.session_bytes(TOPICS)?;
    let mut search = index.session(TOPICS, budget)?;
    search.set_positive_only(true);
    loop {
        let rows = word(&mut input)? as usize;
        if rows == 0 {
            break;
        }
        let articles = block(&mut input, rows)?;
        let start = Instant::now();
        let mut decisions = vec![0; rows * TOPICS];
        for (i, flags) in decisions.as_chunks_mut::<TOPICS>().0.iter_mut().enumerate() {
            let row = articles.row(i)?;
            if !row.is_empty() {
                for &(topic, score) in search.search(row)? {
                    if score < 0.18 {
                        break;
                    }
                    flags[topics[topic]] = 1;
                }
            }
        }
        out.write_all(&(start.elapsed().as_nanos() as u64).to_le_bytes())?;
        out.write_all(&decisions)?;
        out.flush()?;
    }
    writeln!(
        out,
        "{}",
        serde_json::json!({"build_ns":build, "active":topics.len(), "index_bytes":index.storage_bytes(),
            "session_bytes":budget, "peak_bytes":proc_memstat::snapshot().peak_rss})
    )?;
    Ok(())
}
