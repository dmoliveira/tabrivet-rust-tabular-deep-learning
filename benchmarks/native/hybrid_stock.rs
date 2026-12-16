//! Incoming shopper stock comparison. See benchmarks/hybrid-stock-protocol.md.
mod call_clock;
#[path = "../../examples/retail/checksum.rs"]
mod checksum;
#[path = "hybrid_stock/oracle.rs"]
mod oracle;
#[path = "../../examples/retail/mod.rs"]
mod retail;

use anyhow::{Result, ensure};
use call_clock::{measure, ns};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{hint::black_box, io, path::PathBuf, time::Instant};
use tabrivet::{
    ProcessMemory,
    baskets::PurchaseLog,
    features::Tfidf,
    matrix::{CsrMatrix, HybridIndex, HybridQuery, HybridSession},
};

const LIMIT: usize = 64 << 20;
const K: usize = 50;
type Hit = (u32, f32);
type Pairs = Vec<(u32, u32)>;
type Row = (u64, Vec<u32>, Vec<u32>, Pairs, Pairs);

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Reference,
    After,
    Within,
}

#[derive(Parser)]
struct Args {
    data: PathBuf,
    cutoff: u32,
    mode: Mode,
    passes: usize,
    #[arg(long)]
    histogram: bool,
}

struct Workload {
    cutoff: u32,
    history: CsrMatrix,
    index: HybridIndex,
    graph_sha256: String,
}

impl Workload {
    fn eligible(&self) -> Vec<u32> {
        let items = self.history.shape().1;
        let mut ids = Vec::with_capacity(items.div_ceil(4));
        ids.extend((0..items as u32).step_by(4));
        ids
    }

    fn output(&self, hash: Sha256) -> Value {
        let (shoppers, items) = self.history.shape();
        json!({
            "cutoff": self.cutoff, "items": items, "shoppers": shoppers,
            "index_bytes": self.index.sparse_bytes(), "graph_sha256": self.graph_sha256,
            "answers_sha256": hex::encode(hash.finalize()),
        })
    }
}

fn record(hash: &mut Sha256, hits: &[Hit]) {
    hash.update([hits.len() as u8]);
    for &(id, score) in hits {
        hash.update(id.to_le_bytes());
        hash.update(score.to_bits().to_le_bytes());
    }
}

fn collect(output: &mut Vec<Hit>, hits: &[Hit], ids: &[u32], within: bool) {
    output.clear();
    if within {
        output.extend_from_slice(hits);
    } else {
        output.extend(
            hits.iter()
                .copied()
                .filter(|(id, _)| ids.binary_search(id).is_ok()),
        );
    }
}

fn search<'a>(
    session: &'a mut HybridSession<'_>,
    query: HybridQuery<&CsrMatrix>,
    i: usize,
    ids: &[u32],
    within: bool,
) -> Result<&'a [Hit]> {
    let row = query.row(i)?;
    if within {
        session.search_within(row, ids, K)
    } else {
        session.search_with(row, K)
    }
}

fn timed(work: &Workload, args: &Args, load_ns: u64) -> Result<Value> {
    let query = HybridQuery::new(&work.history);
    let rows: Vec<_> = (0..work.history.shape().0).collect();
    let within = matches!(args.mode, Mode::Within);
    let start = Instant::now();
    let mut session = work.index.session();
    let ids = work.eligible();
    let mut output = Vec::with_capacity(K);
    let setup_ns = ns(start);
    ensure!(ids.capacity() == ids.len() && output.capacity() == K);

    let call = |session: &mut HybridSession<'_>, output: &mut Vec<Hit>, i| -> Result<()> {
        let hits = search(session, query, i, &ids, within)?;
        collect(output, hits, &ids, within);
        black_box(output.as_slice());
        Ok(())
    };
    let start = Instant::now();
    call(&mut session, &mut output, 0)?;
    let first_ns = ns(start);
    let mut hash = Sha256::new();
    for &i in &rows {
        call(&mut session, &mut output, i)?;
        record(&mut hash, &output);
    }
    let buffer_bytes = session.buffer_bytes() + output.capacity() * 8;
    let mut timing = measure(&rows, args.passes, args.histogram, |&i| {
        call(&mut session, &mut output, i)
    })?;
    ensure!(
        session.buffer_bytes() + output.capacity() * 8 == buffer_bytes,
        "buffers grew"
    );
    timing["load_ns"] = load_ns.into();
    timing["setup_ns"] = setup_ns.into();
    timing["first_ns"] = first_ns.into();
    timing["buffer_bytes"] = buffer_bytes.into();
    timing["output"] = work.output(hash);
    timing["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    Ok(timing)
}

#[derive(Serialize)]
struct Reference {
    window_sha256: String,
    queries_sha256: String,
    outputs: [Value; 2],
    rows: Vec<Row>,
}

fn bits(hits: &[Hit]) -> impl Iterator<Item = (u32, u32)> + '_ {
    hits.iter().map(|&(id, score)| (id, score.to_bits()))
}

fn verify(
    work: &Workload,
    expected: &[[Vec<Hit>; 2]],
    rows: &mut [Row],
    within: bool,
) -> Result<Value> {
    let ids = work.eligible();
    let query = HybridQuery::new(&work.history);
    let batch = if within {
        work.index.search_within(query, &ids, K, LIMIT)?
    } else {
        work.index.search_with(query, K, LIMIT)?
    };
    ensure!(batch.shape() == work.history.shape());
    let mut session = work.index.session();
    let mut output = Vec::with_capacity(K);
    let mut hash = Sha256::new();
    let mut next = 0;
    let emit = |i: usize, callback: &[Hit]| -> Result<()> {
        ensure!(i == next && i < rows.len(), "unexpected callback row {i}");
        let mut ranked = batch.row(i)?.to_vec();
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let resident = search(&mut session, query, i, &ids, within)?;
        let raw = &expected[i][usize::from(within)];
        // Also check unavailable hits in the unrestricted SDK result.
        let answer: Pairs = bits(raw).filter(|(id, _)| within || id % 4 == 0).collect();
        for (api, hits) in [
            ("batch", ranked.as_slice()),
            ("callback", callback),
            ("session", resident),
        ] {
            ensure!(
                bits(hits).eq(bits(raw)),
                "{api} mismatch at row {i}, within={within}"
            );
            collect(&mut output, hits, &ids, within);
            ensure!(
                bits(&output).eq(answer.iter().copied()),
                "{api} filter mismatch at row {i}"
            );
        }
        record(&mut hash, &output);
        if within {
            rows[i].4 = answer;
        } else {
            rows[i].3 = answer;
        }
        next += 1;
        Ok(())
    };
    if within {
        work.index.search_each_within(query, &ids, K, emit)?;
    } else {
        work.index.search_each_with(query, K, emit)?;
    }
    ensure!(next == rows.len(), "missing callback rows");
    Ok(work.output(hash))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cutoff = args.cutoff;
    let reference = matches!(args.mode, Mode::Reference);
    if reference {
        ensure!(matches!(cutoff, 243 | 304) && args.passes == 1 && !args.histogram);
    } else {
        ensure!(cutoff == 304 && args.passes == 10);
    }
    let start = Instant::now();
    let retail::Retail { names, mut events } = retail::load(&args.data)?;
    let end = if reference { cutoff + 61 } else { cutoff };
    events.retain(|e| e.0 < end);
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    drop(names);
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let past = log.before(cutoff)?;
    let shoppers = past.shoppers();
    let (base, incoming): (Vec<_>, Vec<_>) =
        (0..shoppers.len()).partition(|&i| shoppers[i] % 2 == 0);
    let graph = past
        .history()
        .select_rows(&base, LIMIT)?
        .presence_neighbors(10, 1, LIMIT)?;
    let graph_sha256 = checksum::digest(&graph, None)?;
    let history = past.history().select_rows(&incoming, LIMIT)?;
    let count = match (cutoff, history.shape().1) {
        (243, 128) => 1460,
        (243, 2877) => 1569,
        (304, 128) => 1675,
        (304, 2877) => 1801,
        _ => anyhow::bail!("unexpected catalog"),
    };
    ensure!(incoming.len() == count, "unexpected incoming shopper count");

    let make_workload = |history, text, graph| -> Result<Workload> {
        let index = HybridIndex::new(text, graph, LIMIT)?.exclude_seen();
        Ok(Workload {
            cutoff,
            history,
            index,
            graph_sha256,
        })
    };
    if reference {
        let labels = log.labels_until(&past, end)?;
        let window_sha256 = checksum::digest(past.history(), Some((shoppers, &labels)))?;
        let labels = labels.select_rows(&incoming, LIMIT)?;
        let ids: Vec<_> = incoming.iter().map(|&i| shoppers[i]).collect();
        drop(past);
        drop(log);
        let expected = oracle::products(&history, &text, &graph)?;
        let work = make_workload(history, text, graph)?;
        let queries_sha256 = checksum::digest(&work.history, Some((&ids, &labels)))?;
        let mut rows = Vec::with_capacity(count);
        let columns = |row: &[Hit]| row.iter().map(|e| e.0).collect::<Vec<_>>();
        for (i, id) in ids.into_iter().enumerate() {
            rows.push((
                id,
                columns(work.history.row(i)?),
                columns(labels.row(i)?),
                vec![],
                vec![],
            ));
        }
        let outputs = [
            verify(&work, &expected, &mut rows, false)?,
            verify(&work, &expected, &mut rows, true)?,
        ];
        let result = Reference {
            window_sha256,
            queries_sha256,
            outputs,
            rows,
        };
        serde_json::to_writer(io::stdout().lock(), &result)?;
    } else {
        drop(past);
        drop(log);
        let work = make_workload(history, text, graph)?;
        println!("{}", timed(&work, &args, ns(start))?);
    }
    Ok(())
}
