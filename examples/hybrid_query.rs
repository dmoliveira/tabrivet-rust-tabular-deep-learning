//! Change a shopper's content and behavioral inputs without rebuilding the index.
mod retail;

use anyhow::{Result, ensure};
use clap::Parser;
use std::path::PathBuf;
use tabrivet::{
    baskets::PurchaseLog,
    features::Tfidf,
    matrix::{HybridIndex, HybridQuery},
    ranking::report_discovery,
};

#[derive(Parser)]
#[command(about = "Compare four ways to use purchase history on August–September validation")]
struct Args {
    /// Prepared catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// A purchase this many days ago has half the weight of a purchase today.
    #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(u32).range(1..))]
    half_life_days: u32,
    /// Show the first three suggestions for a local shopper ID.
    #[arg(long)]
    shopper: Option<u64>,
    /// Sorted available product IDs, e.g. --within 0,4,8,12. Omit for all products.
    #[arg(long, value_delimiter = ',')]
    within: Option<Vec<u32>>,
    /// Hide earlier purchases from both sources before voting.
    #[arg(long)]
    exclude_seen: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text.clone(), events)?;
    let half_life_days = args.half_life_days;
    // ANCHOR: queries
    let budget = 64 << 20;
    let (past, recent) = log.before_with_decay(243, half_life_days, budget)?;
    let history = past.history();
    let graph = history.presence_neighbors(10, 1, budget)?;
    let index = HybridIndex::new(text, graph, budget)?;
    let count = HybridQuery::new(history);
    let queries = [
        ("Count", count),
        ("Both", count.with_content(&recent).with_behavior(&recent)),
        ("Text", count.with_content(&recent)),
        ("Buyers", count.with_behavior(&recent)),
    ];
    // ANCHOR_END: queries
    let index = if args.exclude_seen {
        index.exclude_seen()
    } else {
        index
    };
    let available = args.within.as_deref();
    let labels = log.labels_until(&past, 304)?;
    let row = args
        .shopper
        .map(|id| {
            past.shoppers()
                .binary_search(&id)
                .map_err(|_| anyhow::anyhow!("no purchases before August for shopper {id}"))
        })
        .transpose()?;
    let mut session = index.session();
    println!(
        "{} products · {} earlier shoppers · August–September validation",
        names.len(),
        past.shoppers().len()
    );
    println!(
        "Half-life {half_life_days} days · extra CSR {} bytes",
        recent.summary().sparse_bytes
    );
    if let Some(ids) = available {
        println!(
            "{} available products · all future purchases count toward recall",
            ids.len()
        );
    }
    if args.exclude_seen {
        println!("Exclude all products in the original history before voting");
    }
    println!("Recent in   NDCG@10 ↑   Recall@50 ↑   Buyers with a first-time hit@10 ↑");
    for (name, query) in queries {
        // ANCHOR: batch
        let pool = match available {
            Some(ids) => index.search_within(query, ids, 50, budget)?,
            None => index.search_with(query, 50, budget)?,
        };
        let report = report_discovery(history, &labels, pool.ranked_columns(), &[10, 50])?;
        // ANCHOR_END: batch
        let ranking = &report.recommendations.ranking.at_k;
        println!(
            "{name:<10} {:>10.5} {:>11.2}%   {}",
            ranking[0].ndcg,
            100. * ranking[1].recall,
            report.at_k[0].groups_with_new_hit
        );
        if let Some(i) = row {
            let hits = match available {
                Some(ids) => session.search_within(query.row(i)?, ids, 50)?,
                None => session.search_with(query.row(i)?, 50)?,
            };
            ensure!(
                hits.iter()
                    .map(|p| p.0)
                    .eq(pool.ranked_columns().nth(i).unwrap())
            );
            for &(id, score) in hits.iter().take(3) {
                println!("  {score:.5}  {id:>4}  {}", names[id as usize]);
            }
        }
    }
    Ok(())
}
