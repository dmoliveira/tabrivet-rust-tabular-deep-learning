//! Recommend active, unseen products on demand, in request order.
#[path = "retail/active.rs"]
mod active;
#[path = "retail/online.rs"]
mod online;
mod retail;

use anyhow::{Result, ensure};
use clap::Parser;
use online::Products;
use std::path::PathBuf;
use tabrivet::{IndexPrecision, baskets::PurchaseLog, features::Tfidf};

#[derive(Parser)]
#[command(about = "Build one profile at a time and stream ranked products as CSV")]
struct Args {
    /// Catalog and purchase CSVs from the same extraction.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Local shopper IDs. Keep duplicates and requests with no suggestions.
    #[arg(long, value_delimiter = ',', default_value = "0,3976,0")]
    shopper: Vec<u64>,
    /// Use purchases strictly before this day; 304 is 1 October 2011.
    #[arg(long, default_value_t = 304)]
    before: u32,
    /// Maximum results per shopper (1–65,536).
    #[arg(long, default_value_t = 5)]
    top_k: usize,
    /// Quantize the search only. Profiles always use the original weights.
    #[arg(long, value_enum, default_value = "f32")]
    precision: IndexPrecision,
    /// Combined logical budget for history, projection, eligible IDs and search.
    #[arg(long, default_value_t = 1 << 20)]
    max_bytes: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let active = active::recent(&events, args.before);
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let products = Products::new(text, args.precision)?;
    let items = products.vectors();
    let index = &products.index;

    // ANCHOR: reserve
    let history_bytes = log.history_session_bytes();
    let profile_bytes = items.product_session_bytes()?;
    let search_bytes = index.session_bytes(args.top_k)?;
    let id_bytes = size_of_val(active.as_slice());
    let required = history_bytes + profile_bytes + search_bytes + id_bytes;
    ensure!(
        required <= args.max_bytes,
        "caller needs {required} bytes, budget is {}",
        args.max_bytes
    );
    let mut histories = log.history_session(history_bytes)?;
    let mut profiles = items.product_session(profile_bytes)?;
    let mut search = index.session(args.top_k, search_bytes)?;
    let mut eligible = Vec::with_capacity(active.len());
    // ANCHOR_END: reserve
    let mut csv = csv::Writer::from_writer(std::io::stdout().lock());
    csv.write_record([
        "row",
        "shopper",
        "status",
        "rank",
        "item",
        "cosine",
        "description",
    ])?;
    // ANCHOR: suggest
    for (row, &shopper) in args.shopper.iter().enumerate() {
        let history = histories.row(args.before, shopper);
        let query = profiles.normalized_row(history)?;
        if query.is_empty() {
            csv.serialize((row, shopper, "no_profile", "", "", "", ""))?;
            continue;
        }
        active::unseen(&active, history, &mut eligible);
        let hits = search.search_within(query, &eligible)?;
        if hits.is_empty() {
            csv.serialize((row, shopper, "no_candidates", "", "", "", ""))?;
        }
        for (rank, &(id, cosine)) in hits.iter().enumerate() {
            csv.serialize((row, shopper, "ok", rank + 1, id, cosine, &names[id]))?;
        }
    }
    // ANCHOR_END: suggest
    csv.flush()?;
    eprintln!(
        "{} requests · {required} caller bytes: history {history_bytes}, profile {profile_bytes}, eligible IDs {id_bytes}, search {search_bytes}",
        args.shopper.len()
    );
    Ok(())
}
