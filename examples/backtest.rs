//! Forecast five weeks. Recalculate the pooled score from the exported
//! predictions without pairing them with the initial training history.
use anyhow::{Result, ensure};
use tabrivet::{
    BacktestOptions, FoldExport,
    data::{CsvTimeFolds, TimeAxis, TimeSplit},
};

fn main() -> Result<()> {
    let axis = TimeAxis::new("target_time").with_origin("origin_time");
    let split = TimeSplit {
        test_rows: Some(1008),
        selection_rows: 1008,
        gap: 5,
        ..Default::default()
    };
    let plan = CsvTimeFolds::from_recipe("examples/energy/forecast.yaml", axis, split)?;
    let temp = tempfile::tempdir()?;
    let run = temp.path().join("weeks");
    let options = BacktestOptions {
        out_of_fold: true,
        ..Default::default()
    };
    let report = plan.backtest_with(&run, options)?;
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

    // Only report.json, out-of-fold.csv and the original source are needed.
    // The prefix is checked but only the later test rows receive scores.
    let export = FoldExport::open(&run)?;
    ensure!(export.first_source_row() == report.folds[0].window.test.start + 1);
    let replay = export.score_predictions("examples/energy/train.csv", "appliances_wh", None)?;
    ensure!(replay.input_sha256 == report.source.sha256);
    ensure!((replay.report.metrics.score() - report.pooled.score()).abs() < 1e-9);
    println!(
        "{} verified rows · RMSE ↓ pooled {:.4} Wh · mean weekly {:.4} Wh",
        replay.report.metrics.rows(),
        report.pooled.score(),
        report.equal_fold.score()
    );
    println!(
        "Backtest: {:.3} s · {}",
        report.elapsed_seconds, report.memory
    );
    Ok(())
}
