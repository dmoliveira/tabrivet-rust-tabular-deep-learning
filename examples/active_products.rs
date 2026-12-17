//! Filter a global shortlist or look up only recently active, unseen products.
//! Run offline with `cargo run --no-default-features --example active_products`.
#[path = "retail/active.rs"]
mod active;
mod retail;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use std::path::PathBuf;
use tabrivet::{IndexPrecision, baskets::PurchaseLog, features::Tfidf, ranking::CosineIndex};

#[derive(Parser)]
struct Args {
    /// Folder with catalog.csv and events.csv from the same extraction.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Shopper ID in this event log.
    #[arg(long, default_value_t = 0)]
    shopper: u64,
    /// Maximum number of products to suggest.
    #[arg(long, default_value_t = 5)]
    top_k: usize,
    /// Round both product and shopper vectors for int8.
    #[arg(long, value_enum, default_value = "f32")]
    precision: IndexPrecision,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cutoff = 304; // 1 October 2011
    let budget = 64 << 20;
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let active = active::recent(&events, cutoff);
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let past = log.before(cutoff)?;
    let row = past
        .shoppers()
        .binary_search(&args.shopper)
        .ok()
        .context("no earlier purchases for this shopper")?;

    // Build the profile from *every* previous purchase, even products that
    // cannot be recommended. Only the output list is restricted.
    let history = past.history().select_rows(&[row], budget)?;
    let mut profile = history.mul_sparse(&text, budget)?;
    profile.normalize_rows();
    let queries = profile.to_dense(budget)?;
    let query = queries.row(0)?;
    let catalog = text.to_dense(budget)?;
    let index = match args.precision {
        IndexPrecision::F32 => CosineIndex::from_embeddings(catalog)?,
        IndexPrecision::Int8 => CosineIndex::quantized(catalog.rows())?,
    };

    // ANCHOR: search
    let mut eligible = Vec::with_capacity(active.len());
    active::unseen(&active, history.row(0)?, &mut eligible);
    let mut after = index.search(query, args.top_k)?;
    after.retain(|(id, _)| eligible.binary_search(id).is_ok());
    let within = index.search_within(query, &eligible, args.top_k)?;
    ensure!(
        within.starts_with(&after),
        "unexpected change in rank order"
    );
    // ANCHOR_END: search

    println!(
        "{} products · {} active · {} eligible · {} index bytes",
        names.len(),
        active.len(),
        eligible.len(),
        index.storage_bytes()
    );
    println!(
        "After: {} · Within: {} · cosine ↑",
        after.len(),
        within.len()
    );
    for (rank, &(id, score)) in within.iter().enumerate() {
        let source = if rank < after.len() { "both" } else { "refill" };
        println!(
            "{:>2}. {source:6}  {score:.5}  {id} · {}",
            rank + 1,
            names[id]
        );
    }
    Ok(())
}
