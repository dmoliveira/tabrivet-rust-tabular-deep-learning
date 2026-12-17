//! Recommend active, unseen products on demand, in request order.
#[path = "retail/active.rs"]
mod active;
#[path = "retail/counts.rs"]
mod counts;
#[path = "retail/online.rs"]
mod online;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use online::Products;
use std::path::PathBuf;
use tabrivet::{
    IndexPrecision,
    features::Tfidf,
    matrix::CsrMatrix,
    ranking::{InvertedCosineIndex, SparseCosineSession},
};

#[derive(Parser)]
#[command(about = "Build one profile at a time and stream ranked products as CSV")]
struct Args {
    /// Catalog and purchase CSVs from the same extraction.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Stream named CSV columns and reject more than this many events, including duplicates.
    #[arg(long, value_name = "ROWS")]
    max_events: Option<u32>,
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
    /// Accumulate scores by word instead of scanning eligible product rows.
    #[arg(long)]
    inverted: bool,
    /// Reuse at most N product sums at a time. Smaller tiles repeat more list lookups.
    #[arg(long, requires = "inverted", value_name = "N")]
    tile_products: Option<usize>,
    /// Stop at the last strictly positive cosine, even if fewer than top-k remain.
    #[arg(long)]
    positive_only: bool,
    /// Combined logical budget for history, projection, eligible IDs and search.
    #[arg(long, default_value_t = 1 << 20)]
    max_bytes: usize,
}

enum Catalog {
    Rows(Products),
    Postings(InvertedCosineIndex, CsrMatrix, usize),
}

impl Catalog {
    fn new(text: CsrMatrix, args: &Args) -> Result<Self> {
        let products = Products::new(text, args.precision)?;
        if !args.inverted {
            return Ok(Self::Rows(products));
        }
        let (words, rows) = products.index.into_inverted_with_items(64 << 20)?;
        let items = rows
            .or(products.original)
            .context("missing projection matrix")?;
        let tile = args.tile_products.unwrap_or(words.shape().0);
        Ok(Self::Postings(words, items, tile))
    }

    fn vectors(&self) -> &CsrMatrix {
        match self {
            Self::Rows(products) => products.vectors(),
            Self::Postings(_, items, _) => items,
        }
    }

    fn session_bytes(&self, k: usize) -> Result<usize> {
        match self {
            Self::Rows(products) => products.index.session_bytes(k),
            Self::Postings(words, _, tile) => words.tiled_session_bytes(k, *tile),
        }
    }

    fn session(&self, k: usize, limit: usize) -> Result<SparseCosineSession<'_>> {
        match self {
            Self::Rows(products) => products.index.session(k, limit),
            Self::Postings(words, _, tile) => words.tiled_session(k, *tile, limit),
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let names = counts::names(&args.data)?;
    // ANCHOR: events
    let log = counts::load(&args.data, names.len(), args.max_events)?;
    let active = log.purchased_items(args.before.saturating_sub(7)..args.before)?;
    // ANCHOR_END: events
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let index = Catalog::new(text, &args)?;
    let items = index.vectors();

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
    search.set_positive_only(args.positive_only);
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
            let reason = if eligible.is_empty() {
                "no_candidates"
            } else {
                "no_positive"
            };
            csv.serialize((row, shopper, reason, "", "", "", ""))?;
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
