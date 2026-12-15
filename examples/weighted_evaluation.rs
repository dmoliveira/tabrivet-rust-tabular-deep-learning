//! Compare two fixed predictions per recording and per listener.
use anyhow::Result;
use std::path::Path;
use tabrivet::{Metrics, PredictionColumns, PredictionCsv};

fn main() -> Result<()> {
    let input = Path::new("examples/bells/listeners.csv");
    for column in ["short", "long"] {
        let mut csv = PredictionCsv::new("seconds", PredictionColumns::Regression(column));
        for weight in [None, Some("listeners")] {
            csv.weight_column = weight;
            let report = csv.report(input)?.report;
            if let Metrics::Regression { rmse, mae, .. } = report.metrics {
                let unit = weight.unwrap_or("recordings");
                println!(
                    "{column} · {} {unit} · RMSE ↓ {rmse:.3} s · MAE ↓ {mae:.3} s",
                    report.weight_sum
                );
            }
        }
    }
    Ok(())
}
