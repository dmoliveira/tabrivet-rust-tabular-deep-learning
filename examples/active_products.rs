//! Filter a global shortlist or look up only recently active, unseen products.
//! Run offline with `cargo run --no-default-features --example active_products`.
#[path = "retail/active.rs"]
mod active;
mod retail;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use std::path::PathBuf;
use tabrivet::{
    IndexPrecision,
    baskets::PurchaseLog,
    features::Tfidf,
    ranking::{CosineIndex, SparseCosineIndex},
};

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
    /// Keep the catalog and shopper profile in CSR format.
    #[arg(long)]
    sparse: bool,
    /// Show the contribution of each shared word for this recommended product ID.
    #[arg(long, requires = "sparse")]
    explain: Option<usize>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cutoff = 304; // 1 October 2011
    let budget = 64 << 20;
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let active = active::recent(&events, cutoff);
    let encoder = Tfidf::fit(&names, 16_384)?;
    let text = encoder.transform(&names)?;
    // Build the profile from *every* previous purchase, even products that
    // cannot be recommended. Only the output list is restricted.
    let history = {
        let log = PurchaseLog::from_sparse(text.clone(), events)?;
        let past = log.before(cutoff)?;
        let row = past
            .shoppers()
            .binary_search(&args.shopper)
            .ok()
            .context("no earlier purchases for this shopper")?;
        past.history().select_rows(&[row], budget)?
    };
    let mut profile = history.mul_sparse(&text, budget)?;
    profile.normalize_rows();
    let mut eligible = Vec::with_capacity(active.len());
    active::unseen(&active, history.row(0)?, &mut eligible);
    if args.sparse {
        // ANCHOR: sparse
        let index = match args.precision {
            IndexPrecision::F32 => SparseCosineIndex::new(text)?,
            IndexPrecision::Int8 => SparseCosineIndex::quantized(&text)?,
        };
        let mut search = index.session(args.top_k, budget)?;
        let query = profile.row(0)?;
        // Copy the first list only because we want to compare two calls.
        let mut after = search.search(query)?.to_vec();
        after.retain(|(id, _)| eligible.binary_search(id).is_ok());
        let within = search.search_within(query, &eligible)?;
        // ANCHOR_END: sparse
        ensure!(
            within.starts_with(&after),
            "unexpected change in rank order"
        );
        show(
            &names,
            active.len(),
            eligible.len(),
            index.storage_bytes(),
            after.len(),
            within,
        );
        if let Some(id) = args.explain {
            // ANCHOR: explain
            let &(_, expected) = within
                .iter()
                .find(|&&(i, _)| i == id)
                .context("choose a product ID from the Within list")?;
            let words = encoder.terms().collect::<Vec<_>>();
            println!("Shared words for {id} · signed contributions");
            let score = search.explain(query, id, |term| {
                println!("{:+.8}  {}", term.contribution, words[term.column as usize]);
                Ok(())
            })?;
            ensure!(score.to_bits() == expected.to_bits(), "score changed");
            println!("Cosine ↑ {score:.8}");
            // ANCHOR_END: explain
        }
        println!("{} caller bytes", search.buffer_bytes());
        return Ok(());
    }
    let queries = profile.to_dense(budget)?;
    let query = queries.row(0)?;
    let catalog = text.to_dense(budget)?;
    let index = match args.precision {
        IndexPrecision::F32 => CosineIndex::from_embeddings(catalog)?,
        IndexPrecision::Int8 => CosineIndex::quantized(catalog.rows())?,
    };

    // ANCHOR: search
    let mut after = index.search(query, args.top_k)?;
    after.retain(|(id, _)| eligible.binary_search(id).is_ok());
    let within = index.search_within(query, &eligible, args.top_k)?;
    ensure!(
        within.starts_with(&after),
        "unexpected change in rank order"
    );
    // ANCHOR_END: search

    show(
        &names,
        active.len(),
        eligible.len(),
        index.storage_bytes(),
        after.len(),
        &within,
    );
    Ok(())
}

fn show(
    names: &[String],
    active: usize,
    eligible: usize,
    bytes: usize,
    shared: usize,
    within: &[(usize, f64)],
) {
    println!(
        "{} products · {active} active · {eligible} eligible · {bytes} index bytes",
        names.len()
    );
    println!("After: {shared} · Within: {} · cosine ↑", within.len());
    for (rank, &(id, score)) in within.iter().enumerate() {
        let source = if rank < shared { "both" } else { "refill" };
        println!(
            "{:>2}. {source:6}  {score:.5}  {id} · {}",
            rank + 1,
            names[id]
        );
    }
}
