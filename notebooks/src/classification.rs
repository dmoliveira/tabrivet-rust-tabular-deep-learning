pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 01 · When is a second guess useful?
    //
    // **Iris · multiclass and binary classification** · Run from `notebooks/` with the Rust kernel, or `cargo notebooks classification` from the checkout. Each run needs a fresh output folder. Re-run the setup cell before refitting.

    // ## Fit on 90 flowers
    // Four measurements predict one of three species. The separate `virginica` column is derived from the label. Keep both labels out of the features.

    use tabrivet::{Config, Row, fit};
    let config = Config::load("../examples/iris/multiclass.toml".as_ref())?;
    println!("Inputs: {:?}", config.schema.features);
    let model = fit(&config, run.join("species"))?;

    // ## Inspect mistakes
    // Rows are true species, columns are predictions. **Top-k accuracy ↑** is the share of flowers whose true species appears among the first k guesses. How many misses does a second guess recover?

    let report = model.classification_report(&config.data.validation, 32)?;
    for (class, counts) in report.confusion_matrix.iter().enumerate() {
        println!("Actual {class} → {counts:?}");
    }
    for k in &report.top_k_accuracy[..2] {
        println!("Top-{} hits ↑: {}/{}", k.k, k.hits, report.metrics.rows());
    }
    assert_eq!(report.metrics.rows(), 30);

    // ## Score one flower
    // The first validation row is virginica. Alter petal width (the last measurement) and check the shortlist. The two probabilities retain their share of the full three-class distribution.

    let flower = [7.7, 3.0, 6.1, 2.3].map(Some);
    let shortlist = model.top_classes(Row::new(&flower, &[]), 2)?;
    for guess in &shortlist {
        let name = ["setosa", "versicolor", "virginica"][guess.class];
        println!("{name:12} {:.2}%", guess.probability * 100.);
    }
    assert!(shortlist[0].probability >= shortlist[1].probability);

    // ## Ask a binary question instead
    // Fit a separate model for “is this virginica?”. **ROC AUC ↑** rewards ranking positives above negatives. **Average precision ↑** rewards finding positives early. Higher is better for both. **Brier score ↓** measures squared probability error, so lower is better.

    let binary = Config::load("../examples/iris/binary.toml".as_ref())?;
    let detector = fit(&binary, run.join("binary"))?;
    let scores = detector.classification_report(&binary.data.validation, 32)?;
    println!(
        "ROC AUC ↑: {:?} · average precision ↑: {:?}",
        scores.roc_auc, scores.average_precision
    );
    println!("Brier ↓: {:.4}", scores.brier_score);
    assert!(scores.roc_auc.is_some() && scores.average_precision.is_some());

    // **Try next:** compare the per-class recall in `report.per_class`. These are validation results from a tiny dataset. Keep `test.csv` for one final evaluation.
    Ok(())
}
