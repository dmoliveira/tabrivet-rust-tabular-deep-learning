//! Compare the same three shoppers at four display lengths, without training.
use anyhow::Result;
use tabrivet::{matrix::CsrMatrix, ranking::report_discovery};

fn main() -> Result<()> {
    // ANCHOR: scores
    // Products: mug 0, plate 1, bowl 2, tea 3, jug 4.
    let past = CsrMatrix::from_triplets(3, 5, [(0, 0, 1.)])?;
    let bought = CsrMatrix::from_triplets(3, 5, [(0, 0, 1.), (0, 1, 1.), (0, 3, 1.), (2, 2, 1.)])?;
    let scores = CsrMatrix::from_triplets(3, 5, [(0, 0, 3.), (0, 2, 3.), (0, 3, -1.), (1, 4, 2.)])?;
    let cutoffs = [1, 2, 3, 4];
    let report = scores.report_discovery(&past, &bought, &cutoffs)?;
    // ANCHOR_END: scores

    // ANCHOR: stream
    scores.rank_each(3, |row, hits| {
        println!("Shopper {row}: {hits:?}");
        Ok(())
    })?;
    // ANCHOR_END: stream

    // ANCHOR: lists
    // If a service already chose the order, supply best-first IDs instead.
    let shown = [vec![0, 2, 3], vec![4], vec![]];
    let external = report_discovery(&past, &bought, &shown, &cutoffs)?;
    assert_eq!(external, report);
    // ANCHOR_END: lists

    let rec = &report.recommendations;
    println!("k  recall ↑  repeat hits  first-time hits  products shown");
    for ((s, hits), reach) in rec.ranking.at_k.iter().zip(&report.at_k).zip(&rec.exposure) {
        println!(
            "{}  {:5.1}%    {:>6}       {:>6}           {} / {}",
            s.k,
            100. * s.recall,
            hits.repeat_hits,
            hits.new_hits,
            reach.distinct_items,
            rec.catalog_size,
        );
    }
    Ok(())
}
