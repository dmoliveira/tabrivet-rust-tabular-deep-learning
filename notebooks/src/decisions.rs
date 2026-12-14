pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🔔 08 · When should a classifier raise an alert?
    //
    // **AI4I 2020 · `cargo notebooks decisions`** · [Failure classifier](../examples/maintenance/classifier.yaml) · [Class weights](../examples/maintenance/grid.yaml)

    // ## ⚖️ 1 · Define the decision before looking at scores
    // The table is synthetic. Detect a failure **at this observation** from five measurements and one product type. IDs and the five failure flags are excluded. Suppose a miss costs ten times as much as a false alarm.

    use tabrivet::{Backend, BinaryThreshold, Config, ErrorCosts, Grid, Predictor, tune};
    let costs = ErrorCosts {
        false_positive: 1,
        false_negative: 10,
    };
    let base = Config::load("../examples/maintenance/classifier.yaml".as_ref())?;
    let grid = Grid::load("../examples/maintenance/grid.yaml".as_ref())?;
    lab::settings!(base);
    println!(
        "Inputs: {:?} + {:?}",
        base.schema.features, base.schema.categorical
    );

    // ## 🔎 2 · Compare class weights on validation
    // Train on the first 6,000 rows. On the next 1,500 compare mean **log loss ↓** over three seeds. Lower is better: confident mistakes cost more. Also inspect seed 42 at the default boundary. Always saying “no failure” would already be 98% accurate.

    let search = lab::timed("Search 6 fits", || tune(&base, &grid, run.join("weights")))?;
    println!("Weights       Mean log loss ↓  Caught ↑  False alarms ↓");
    for trial in &search.leaderboard {
        let weights = trial.training.class_weights.as_ref().unwrap();
        let model = Predictor::load(&trial.runs[0].model, Backend::Cpu)?;
        let report = model.classification_report(&base.data.validation, 256)?;
        println!(
            "{weights:?}       {:.4}       {}/{}       {}",
            trial.mean_score,
            report.confusion_matrix[1][1],
            report.per_class[1].support,
            report.confusion_matrix[0][1]
        );
    }
    assert_eq!(search.leaderboard.len(), 2);

    // ## 🎯 3 · Freeze the model, then choose the alert rule
    // Use the first seed of the lowest-loss setting. On 1,250 separate **decision** rows find the cutoff that minimizes `false alarms + 10 × misses`. Save it alongside the model. Choosing the boundary changes decisions, not the probabilities.

    let model = Predictor::load(&search.selected_model, Backend::Cpu)?;
    let decision = base.data.validation.with_file_name("decision.csv");
    let (rule, selection) = model.select_threshold(&decision, 256, costs)?;
    println!(
        "Decision rows · cost {} → {}",
        selection.default.total_cost, selection.selected.total_cost
    );
    assert!(selection.selected.total_cost <= selection.default.total_cost);
    rule.save(&run.join("threshold.json"))?;

    // ## 📊 4 · Compare the two decisions on the final rows
    // Run this after freezing both choices. Inspect misses and false alarms separately. A lower total cost can still mean more work for the people reviewing alerts.

    let saved = BinaryThreshold::load(&run.join("threshold.json"))?;
    let test = base.data.validation.with_file_name("test.csv");
    let result = {
        let detector = model.thresholded(&saved)?;
        let report = detector.evaluate(&test, 256)?;
        detector.predict_csv(&test, &run.join("alerts.csv"), 256)?;
        report
    };
    println!("Test       Caught ↑  Misses ↓  False alarms ↓");
    let mut totals = Vec::new();
    for (name, scores) in [("Default", &result.default), ("Selected", &result.selected)] {
        println!(
            "{name:10}   {:6}    {:6}    {:12}",
            scores.true_positive, scores.false_negative, scores.false_positive
        );
        totals.push((name, scores.total_cost as f64));
    }
    lab::bars(
        &run.join("cost.svg"),
        "Test · false alarms + 10 × misses ↓",
        &totals,
        0,
    )?;

    // **Discuss:** only 24 test rows have a failure. This exercise demonstrates the cost tradeoff, not a forecast. Estimate costs and check new time windows before relying on any threshold. Keep the final test data out of those choices.
    Ok(())
}
