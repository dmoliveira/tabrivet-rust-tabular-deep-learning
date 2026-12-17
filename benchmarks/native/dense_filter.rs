//! One caller, one freshly built index. See benchmarks/dense-filter-protocol.md.
#[path = "../../examples/retail/active.rs"]
mod active;
mod call_clock;
#[path = "../../examples/retail/checksum.rs"]
mod checksum;
#[path = "dense_filter/oracle.rs"]
mod oracle;
#[path = "../../examples/retail/mod.rs"]
mod retail;
#[path = "dense_filter/schema.rs"]
mod schema;

use anyhow::{Context, Result, ensure};
use call_clock::{measure, ns};
use clap::{Parser, ValueEnum};
use schema::{CUTOFFS, ELIGIBLE, ITEMS, Inputs, K, Pair, WIDTH, record, record_ids};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{hint::black_box, io, path::PathBuf, time::Instant};
use tabrivet::{
    Embeddings, IndexPrecision, ProcessMemory,
    baskets::{PurchaseLog, Snapshot},
    features::Tfidf,
    ranking::CosineIndex,
};

const BUDGET: usize = 64 << 20;
type Hit = (usize, f64);

#[derive(Clone, Copy, ValueEnum, PartialEq)]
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
    #[arg(long, value_enum)]
    precision: Option<IndexPrecision>,
    #[arg(long)]
    histogram: bool,
}

fn dense_hash(matrix: &Embeddings) -> String {
    let mut hash = Sha256::new();
    let mut bytes = Vec::with_capacity(4 * WIDTH);
    for row in matrix.rows() {
        bytes.clear();
        bytes.extend(row.iter().flat_map(|x| x.to_le_bytes()));
        hash.update(&bytes);
    }
    hex::encode(hash.finalize())
}

fn bits(hits: &[Hit]) -> impl ExactSizeIterator<Item = Pair> + '_ {
    hits.iter().map(|&(id, score)| (id as u32, score.to_bits()))
}

struct Work<'a> {
    inputs: Inputs,
    active: Vec<usize>,
    past: Snapshot<'a>,
    products: Embeddings,
    queries: Embeddings,
}

fn filter(hits: &mut Vec<Hit>, active: &[usize], history: &[(u32, f32)]) {
    hits.retain(|&(id, _)| {
        active.binary_search(&id).is_ok()
            && history.binary_search_by_key(&(id as u32), |p| p.0).is_err()
    });
}

fn timed(work: Work<'_>, args: &Args, load_ns: u64) -> Result<()> {
    let Work {
        inputs,
        active,
        past,
        products,
        queries,
    } = work;
    let within = args.mode == Mode::Within;
    let precision = args.precision.context("missing precision")?;
    let rows: Vec<_> = (0..inputs.shoppers).collect();
    let start = Instant::now();
    let index = match precision {
        IndexPrecision::F32 => CosineIndex::from_embeddings(products)?,
        IndexPrecision::Int8 => {
            let packed = CosineIndex::quantized(products.rows())?;
            drop(products);
            packed
        }
    };
    let capacity = if within { active.len() } else { 0 };
    let mut ids = Vec::with_capacity(capacity);
    let setup_ns = ns(start);
    let mut search = |i| -> Result<Vec<Hit>> {
        let history = past.history().row(i)?;
        let query = queries.row(i)?;
        if within {
            active::unseen(&active, history, &mut ids);
            index.search_within(query, &ids, K)
        } else {
            let mut hits = index.search(query, K)?;
            filter(&mut hits, &active, history);
            Ok(hits)
        }
    };
    let start = Instant::now();
    drop(black_box(search(0)?));
    let first_ns = ns(start);
    let mut hash = Sha256::new();
    for &i in &rows {
        record(&mut hash, bits(&search(i)?));
    }
    let mut timing = measure(&rows, args.passes, args.histogram, |&i| {
        drop(black_box(search(i)?));
        Ok(())
    })?;
    ensure!(
        ids.capacity() == capacity && active.capacity() == active.len(),
        "unexpected ID capacity"
    );
    timing["load_ns"] = load_ns.into();
    timing["setup_ns"] = setup_ns.into();
    timing["first_ns"] = first_ns.into();
    timing["buffer_bytes"] = ((active.capacity() + capacity) * size_of::<usize>()).into();
    timing["output"] = schema::output(
        &inputs,
        usize::from(precision == IndexPrecision::Int8),
        usize::from(within),
        index.storage_bytes(),
        hash,
    );
    timing["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    println!("{timing}");
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let reference = args.mode == Mode::Reference;
    let cutoff = args.cutoff;
    let window = CUTOFFS
        .iter()
        .position(|&c| c == cutoff)
        .context("unknown cutoff")?;
    ensure!(args.passes == 1 && args.precision.is_none() == reference);
    ensure!(if reference {
        !args.histogram
    } else {
        window == 1
    });
    let start = Instant::now();
    let retail::Retail { names, mut events } = retail::load(&args.data)?;
    let end = if reference { cutoff + 61 } else { cutoff };
    events.retain(|e| e.0 < end);
    let active = active::recent(&events, cutoff);
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    ensure!(text.shape() == (ITEMS, WIDTH));
    drop(names);
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let past = log.before(cutoff)?;
    let mut hash = Sha256::new();
    let mut ids = Vec::with_capacity(active.len());
    for (i, &shopper) in past.shoppers().iter().enumerate() {
        active::unseen(&active, past.history().row(i)?, &mut ids);
        record_ids(&mut hash, shopper, &ids);
    }
    drop(ids);
    let eligible_sha256 = hex::encode(hash.finalize());
    ensure!(eligible_sha256 == ELIGIBLE[window], "changed eligibility");
    let mut profiles = past.history().mul_sparse(&text, BUDGET)?;
    profiles.normalize_rows();
    let queries = profiles.to_dense(BUDGET)?;
    drop(profiles);
    let products = text.to_dense(BUDGET)?;
    drop(text);
    let inputs = Inputs {
        cutoff,
        shoppers: past.shoppers().len(),
        products_sha256: dense_hash(&products),
        profiles_sha256: dense_hash(&queries),
        eligible_sha256,
    };
    let work = Work {
        inputs,
        active,
        past,
        products,
        queries,
    };
    if reference {
        let labels = log.labels_until(&work.past, end)?;
        let window = oracle::check(work, labels)?;
        serde_json::to_writer(io::stdout().lock(), &window)?;
        Ok(())
    } else {
        timed(work, &args, ns(start))
    }
}
