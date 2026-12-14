pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🌸 01 · When is a second guess useful?
    //
    // **Iris · `cargo notebooks classification`** · [Three species](../examples/iris/multiclass.toml) · [One vs. rest](../examples/iris/binary.toml)

    // ## 🌱 1 · Fit on 90 flowers
    // Four measurements predict one of three species. The separate `virginica` column is derived from the label. Keep both labels out of the features.

    use tabrivet::{Config, Row, fit};
    let config = Config::load("../examples/iris/multiclass.toml".as_ref())?;
    println!("Inputs: {:?}", config.schema.features);
    lab::settings!(config);
    let model = lab::timed("Fit species", || fit(&config, run.join("species")))?;

    // ## 📊 2 · Inspect mistakes
    // Rows are true species, columns are predictions. **Top-k accuracy ↑** is the share of flowers whose true species appears among the first k guesses. How many misses does a second guess recover?

    let report = model.classification_report(&config.data.validation, 32)?;
    for (class, counts) in report.confusion_matrix.iter().enumerate() {
        println!("Actual {class} → {counts:?}");
    }
    assert_eq!(report.metrics.rows(), 30);
    let hits = report
        .top_k_accuracy
        .iter()
        .map(|k| k.hits as f64)
        .collect::<Vec<_>>();
    lab::bars(
        &run.join("shortlist.svg"),
        "Validation · correct out of 30 ↑",
        &[("First guess", hits[0]), ("Either guess", hits[1])],
        0,
    )?;

    // ## 🎯 3 · Was the model sure when it was wrong?
    // Group the first guesses by probability. Compare mean confidence (circle) with the fraction correct (diamond). **Expected calibration error (ECE) ↓** averages these absolute gaps, giving each band the weight of its row count.

    lab::reliability!(&run.join("reliability.svg"), "Iris validation", report)?;

    // In our run, the only wrong guess was **82% confident**. Its band has just one flower. A 0% success rate on one example tells us little about the next hundred. [Lesson 14](confidence.ipynb) uses 3,010 letters to study confidence.

    // ## 🔎 4 · Score one flower
    // The first validation row is virginica. Alter petal width (the last measurement) and check the shortlist. The two probabilities retain their share of the full three-class distribution.

    let flower = [7.7, 3.0, 6.1, 2.3].map(Some);
    let shortlist = model.top_classes(Row::new(&flower, &[]), 2)?;
    for guess in &shortlist {
        let name = ["setosa", "versicolor", "virginica"][guess.class];
        println!("{name:12} {:.2}%", guess.probability * 100.);
    }
    assert!(shortlist[0].probability >= shortlist[1].probability);

    // ## 🌿 5 · Ask a binary question instead
    // Fit a separate model for “is this virginica?”. **ROC AUC ↑** rewards ranking positives above negatives. **Average precision ↑** rewards finding positives early. Higher is better for both. **Brier score ↓** measures squared probability error, so lower is better.

    let binary = Config::load("../examples/iris/binary.toml".as_ref())?;
    lab::settings!(binary);
    let detector = lab::timed("Fit detector", || fit(&binary, run.join("binary")))?;
    let scores = detector.classification_report(&binary.data.validation, 32)?;
    if let (Some(auc), Some(ap)) = (scores.roc_auc, scores.average_precision) {
        println!("ROC AUC ↑: {auc:.4} · average precision ↑: {ap:.4}");
    }
    println!("Brier ↓: {:.4}", scores.brier_score);
    assert!(scores.roc_auc.is_some() && scores.average_precision.is_some());

    // **Try next:** compare the per-class recall in `report.per_class`. These are validation results from a tiny dataset. Keep `test.csv` for one final evaluation.
    Ok(())
}
