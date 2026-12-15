//! Inspect a hypothetical all-tied order without training or loading weights.
use anyhow::Result;
use tabrivet::{Config, RankWeighting, data, ranking::ranknet_pairs};

fn main() -> Result<()> {
    let recipe = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
    let view = data::inspect(&recipe)?.preview_query(&recipe, 1, 1)?;
    // Try putting another venue first. Use scores in query order, not pair order.
    let scores = vec![0.; view.grades.len()];
    let sample = ranknet_pairs(
        &view.grades,
        &scores,
        view.pair_seed,
        RankWeighting::NdcgAt10,
    )?;
    println!(
        "{} · {} pairs · shares of query loss",
        view.group,
        sample.pairs.len()
    );
    println!("Preferred row    Other row    Uniform    NDCG@10");
    for pair in &sample.pairs {
        println!(
            "{:>13}    {:>9}    {:>6.2}%    {:>6.2}%",
            view.first_row + pair.higher as u64,
            view.first_row + pair.lower as u64,
            100. / sample.pairs.len() as f64,
            100. * pair.weight,
        );
    }
    Ok(())
}
