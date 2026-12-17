//! Forecast five weeks. Recalculate the pooled score from the exported
//! predictions without pairing them with the initial training history.
use anyhow::{Context, Result, ensure};
use tabrivet::{
    BacktestOptions, Config, PredictionColumns, PredictionCsv,
    data::{CsvTimeFolds, TimeAxis, TimeSplit},
};

fn main() -> Result<()> {
    let config = Config::load("examples/energy/forecast.yaml".as_ref())?;
    let axis = TimeAxis::new("target_time").with_origin("origin_time");
    let split = TimeSplit {
        test_rows: Some(1008),
        selection_rows: 1008,
        gap: 5,
        ..Default::default()
    };
    let plan = CsvTimeFolds::from_config(&config, axis, split)?;
    let temp = tempfile::tempdir()?;
    let options = BacktestOptions {
        out_of_fold: true,
        ..Default::default()
    };
    let report = plan.backtest_with(temp.path().join("weeks"), options)?;
    for week in &report.folds {
        let fit = &week.result;
        println!(
            "Week {} · {} training rows · epoch {} · test RMSE ↓ {:.4} Wh",
            fit.fold + 1,
            fit.train.rows,
            fit.best_epoch,
            fit.metrics.score()
        );
    }

    // The test windows form a contiguous suffix. Count CSV records, not
    // lines. Positions in the plan start at 0; exported source_row starts at 1.
    let first = report.folds[0].window.test.start;
    let labels = temp.path().join("labels.csv");
    let target = &config.schema.target;
    let mut input = csv::Reader::from_path(&config.data.train)?;
    let column = input
        .headers()?
        .iter()
        .position(|name| name == target)
        .context("missing label")?;
    let mut out = csv::Writer::from_path(&labels)?;
    out.write_record(["source_row", target])?;
    let mut row = csv::StringRecord::new();
    let mut index = 0;
    while input.read_record(&mut row)? {
        if index >= first {
            out.serialize((index + 1, &row[column]))?;
        }
        index += 1;
    }
    out.flush()?;

    let export = report.out_of_fold.context("missing export")?;
    let mut scores = PredictionCsv::new(target, PredictionColumns::Regression("prediction"));
    scores.row_id = Some("source_row");
    scores.scores = Some(&export.path);
    let replay = scores.report(&labels)?;
    ensure!(replay.scores_sha256 == Some(export.sha256));
    ensure!((replay.report.metrics.score() - report.pooled.score()).abs() < 1e-9);
    println!(
        "{} verified rows · RMSE ↓ pooled {:.4} Wh · mean weekly {:.4} Wh",
        export.rows,
        report.pooled.score(),
        report.equal_fold.score()
    );
    println!(
        "Backtest: {:.3} s · {}",
        report.elapsed_seconds, report.memory
    );
    Ok(())
}
