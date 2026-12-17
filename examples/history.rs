//! Follow a shopper across windows or export count rows at one cutoff.
mod retail;

use anyhow::{Result, ensure};
use clap::Parser;
use std::path::PathBuf;
use tabrivet::{
    baskets::{HistorySession, PurchaseHistory, PurchaseLog},
    features::Tfidf,
    matrix::CsrMatrix,
};

#[derive(Parser)]
#[command(about = "Follow repeat purchases or export earlier purchase counts as CSV")]
struct Args {
    /// Directory containing catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Local shopper ID. With --counts-before, supply one or more comma-separated IDs.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    shopper: Vec<u64>,
    /// Include a product bought this many days ago or more recently.
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u32).range(1..))]
    within_days: u32,
    /// Export counts strictly before this day instead of looking up later purchases.
    #[arg(long, conflicts_with = "within_days", value_name = "DAY")]
    counts_before: Option<u32>,
    /// Read only events.csv. Give the full catalog width, including unsold products.
    #[arg(long, requires = "counts_before")]
    products: Option<usize>,
    /// Logical CSR limit for the requested rows, including offsets (default: 64 MiB).
    #[arg(long, requires = "counts_before")]
    max_bytes: Option<usize>,
    /// Stream one count row at a time with this budget for reusable session buffers.
    #[arg(long, requires = "counts_before", conflicts_with = "max_bytes")]
    session_bytes: Option<usize>,
}

enum Counts<'a> {
    Owned(CsrMatrix),
    Borrowed(HistorySession<'a>),
}

fn export(mut source: Counts<'_>, day: u32, ids: &[u64]) -> Result<()> {
    let mut csv = csv::Writer::from_writer(std::io::stdout().lock());
    csv.write_record(["row", "shopper", "item", "days"])?;
    let mut stored = 0;
    for (row, &id) in ids.iter().enumerate() {
        let entries = match &mut source {
            Counts::Owned(matrix) => matrix.row(row)?,
            Counts::Borrowed(reader) => reader.row(day, id),
        };
        stored += entries.len();
        if entries.is_empty() {
            csv.serialize((row, id, "", ""))?;
        }
        for &(item, days) in entries {
            csv.serialize((row, id, item, days))?;
        }
    }
    csv.flush()?;
    let (bytes, kind) = match source {
        Counts::Owned(matrix) => (matrix.summary().sparse_bytes, "logical CSR"),
        Counts::Borrowed(reader) => (reader.buffer_bytes(), "retained session"),
    };
    eprintln!(
        "{} rows · {stored} stored counts · {bytes} {kind} bytes",
        ids.len()
    );
    Ok(())
}

fn main() -> Result<()> {
    let Args {
        data,
        shopper: ids,
        within_days,
        counts_before,
        products,
        max_bytes,
        session_bytes,
    } = Args::parse();
    ensure!(
        counts_before.is_some() || ids.len() == 1,
        "use --counts-before DAY for multiple shopper IDs"
    );
    if let Some(day) = counts_before {
        let (products, events) = match products {
            Some(width) => {
                let events = csv::Reader::from_path(data.join("events.csv"))?
                    .deserialize()
                    .collect::<csv::Result<Vec<_>>>()?;
                (width, events)
            }
            None => {
                let retail::Retail { names, events } = retail::load(&data)?;
                (names.len(), events)
            }
        };
        let log = PurchaseHistory::new(products, events)?;
        let source = match session_bytes {
            Some(limit) => Counts::Borrowed(log.history_session(limit)?),
            None => Counts::Owned(log.history_for(day, &ids, max_bytes.unwrap_or(64 << 20))?),
        };
        return export(source, day, &ids);
    }
    let retail::Retail { names, events } = retail::load(&data)?;
    // ANCHOR: log
    let items = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(items, events)?;
    // ANCHOR_END: log
    let shopper = ids[0];
    println!("Shopper {shopper} · recent = last {within_days} days · 61 days of labels");
    // ANCHOR: windows
    for day in [121, 182, 243] {
        let (past, labels) = log.window(day..day + 61)?;
        let Ok(row) = past.shoppers().binary_search(&shopper) else {
            println!("Day {day}: no earlier purchases");
            continue;
        };
        let history = past.history().row(row)?;
        let ages = past.item_ages(row)?;
        let mut recent = 0;
        let mut bought_again = 0;
        for (&(item, _), &age) in history.iter().zip(ages) {
            if age <= within_days {
                recent += 1;
                bought_again += usize::from(labels.get(row, item as usize)? > 0.);
            }
        }
        println!(
            "Day {day}: {} products in history · {recent} recent · {bought_again} of those bought again",
            history.len()
        );
    }
    // ANCHOR_END: windows
    Ok(())
}
