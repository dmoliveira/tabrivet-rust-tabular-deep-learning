//! Inspect one shopper at successive cutoffs, without fitting a model.
mod retail;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use tabrivet::{baskets::PurchaseLog, features::Tfidf};

#[derive(Parser)]
#[command(about = "Which recently bought items did this shopper buy again?")]
struct Args {
    /// Directory containing catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// Local shopper ID, not the row number in a particular window.
    #[arg(long, default_value_t = 0)]
    shopper: u64,
    /// Include a product bought this many days ago or more recently.
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u32).range(1..))]
    within_days: u32,
}

fn main() -> Result<()> {
    let Args {
        data,
        shopper,
        within_days,
    } = Args::parse();
    let retail::Retail { names, events } = retail::load(&data)?;
    println!("Shopper {shopper} · recent = last {within_days} days · 61 days of labels");
    // ANCHOR: windows
    let items = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(items, events)?;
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
