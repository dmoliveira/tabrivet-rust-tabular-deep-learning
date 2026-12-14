//! Build a shopper profile without loading a model or a training backend.
use anyhow::{Result, ensure};
use tabrivet::{
    features::Tfidf,
    matrix::CsrMatrix,
    ranking::{neighbors, top_k},
};

fn main() -> Result<()> {
    // ANCHOR: text
    let mut names = Vec::new();
    for record in csv::Reader::from_path("examples/retail/catalog.csv")?.deserialize() {
        let (item, name): (usize, String) = record?;
        ensure!(item == names.len(), "expected catalog order");
        names.push(name);
    }
    let encoder = Tfidf::fit(&names, 1024)?;
    let text = encoder.transform(&names)?;
    println!("Product × word: {:?}", text.shape());
    let items = text.to_dense(1 << 20)?; // at most 1 MiB for the output
    // ANCHOR_END: text

    // ANCHOR: row
    let mut visits = Vec::new();
    for event in csv::Reader::from_path("examples/retail/events.csv")?.deserialize() {
        let (day, shopper, item): (u32, u64, usize) = event?;
        if day >= 243 {
            break; // sorted by day, stop before 1 August 2011
        }
        if shopper == 0 {
            visits.push((0, item, 1.));
        }
    }
    let history = CsrMatrix::from_triplets(1, names.len(), visits)?;
    let mut profile = vec![0.; items.width()];
    history.mul_dense_row(0, &items, &mut profile)?;
    println!("Distinct products: {}", history.row(0)?.len());
    // ANCHOR_END: row

    // ANCHOR: sparse-row
    let mut scratch = vec![0.; text.shape().1];
    history.mul_sparse_row(0, &text, &mut scratch)?;
    assert_eq!(scratch, profile);
    // ANCHOR_END: sparse-row

    // ANCHOR: inspect
    let words = encoder.terms().collect::<Vec<_>>();
    let weights = profile.iter().copied().map(f64::from).collect::<Vec<_>>();
    for col in top_k(&weights, 3)? {
        println!("{}: {:.2}", words[col], weights[col]);
    }
    for (item, score) in neighbors(&profile, items.rows(), 3)? {
        println!("Cosine {score:.3} · {}", names[item as usize]);
    }
    // ANCHOR_END: inspect
    Ok(())
}
