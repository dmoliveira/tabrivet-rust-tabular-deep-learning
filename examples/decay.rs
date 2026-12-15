//! Compare two repeat bonuses for the same shoppers and graph. Keep the
//! complete purchase history even when a weight rounds to zero.
mod retail;

use anyhow::{Result, ensure};
use clap::Parser;
use std::path::PathBuf;
use tabrivet::{baskets::PurchaseLog, features::Tfidf, ranking::report_discovery};

#[derive(Parser)]
#[command(about = "Give recent purchase days more weight on Online Retail validation")]
struct Args {
    /// Directory containing catalog.csv and events.csv.
    #[arg(long, default_value = "examples/retail")]
    data: PathBuf,
    /// A purchase this many days ago contributes half a point.
    #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(u32).range(1..))]
    half_life_days: u32,
    /// Multiply either bonus by this amount before choosing 50 products.
    #[arg(long, default_value_t = 1.)]
    weight: f32,
    /// Also show the top five products for one local shopper ID.
    #[arg(long)]
    shopper: Option<u64>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.weight.is_finite() && args.weight >= 0.,
        "expected a finite nonnegative bonus"
    );
    let retail::Retail { names, events } = retail::load(&args.data)?;
    let items = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(items, events)?;
    let (half_life_days, weight) = (args.half_life_days, args.weight);
    // ANCHOR: snapshot
    let budget = 64 << 20;
    let (past, recent) = log.before_with_decay(243, half_life_days, budget)?;
    let history = past.history();
    let graph = history.peer_votes(20, budget)?;
    let labels = log.labels_until(&past, 304)?;
    // ANCHOR_END: snapshot
    let row = args
        .shopper
        .map(|id| {
            past.shoppers()
                .binary_search(&id)
                .map_err(|_| anyhow::anyhow!("no purchases before August for shopper {id}"))
        })
        .transpose()?;

    println!(
        "{} products · {} earlier shoppers · August–September validation",
        names.len(),
        past.shoppers().len()
    );
    println!(
        "Weight {weight} · half-life {half_life_days} days · extra CSR {} bytes",
        recent.summary().sparse_bytes
    );
    println!("Bonus     NDCG@10 ↑   Recall@50 ↑   Repeat / new hits@10");
    for (name, bonus) in [("Counts", history), ("Recent", &recent)] {
        // ANCHOR: search
        let pool = history.mul_sparse_add_top_k(&graph, bonus, weight, 50, budget)?;
        let report = report_discovery(history, &labels, pool.ranked_columns(), &[10, 50])?;
        // ANCHOR_END: search
        let ranking = &report.recommendations.ranking.at_k;
        let hits = report.at_k[0];
        println!(
            "{name:<8} {:>10.5} {:>11.2}%   {} / {}",
            ranking[0].ndcg,
            100. * ranking[1].recall,
            hits.repeat_hits,
            hits.new_hits
        );
        if let Some(i) = row {
            for id in pool.ranked_columns().nth(i).unwrap().into_iter().take(5) {
                let j = id as usize;
                println!(
                    "  {id:>4}  {} · {:.0} days bought · bonus {:.3}",
                    names[j],
                    history.get(i, j)?,
                    weight * bonus.get(i, j)?
                );
            }
        }
    }
    Ok(())
}
