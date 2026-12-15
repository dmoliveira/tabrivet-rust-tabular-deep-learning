//! Recompute the meter lesson and compare frozen predictions across time.
use super::{Group, generated, number, panel, signals::Predictions};
use crate::compare::digest;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{fmt::Write, path::Path};

const RULES: [&str; 6] = [
    "Persistence",
    "Day ago",
    "Week ago",
    "Training mean",
    "Trailing hour",
    "Model",
];

#[derive(Deserialize)]
struct Reading {
    target_time: String,
    origin_time: String,
    now_wh: u16,
    day_ago_wh: u16,
    week_ago_wh: u16,
    mean_hour_wh: f64,
    mean_day_wh: f64,
    lights_wh: f32,
    kitchen_c: f32,
    kitchen_rh: f32,
    living_c: f32,
    living_rh: f32,
    appliances_wh: u16,
}

impl Reading {
    // Compare in the same f32 units as `describe`; score forecasts in f64.
    fn inputs(&self) -> [f32; 10] {
        [
            self.now_wh.into(),
            self.day_ago_wh.into(),
            self.week_ago_wh.into(),
            self.mean_hour_wh as f32,
            self.mean_day_wh as f32,
            self.lights_wh,
            self.kitchen_c,
            self.kitchen_rh,
            self.living_c,
            self.living_rh,
        ]
    }
}

fn readings(split: &str) -> Result<csv::DeserializeRecordsIntoIter<std::fs::File, Reading>> {
    Ok(csv::Reader::from_path(format!("examples/energy/{split}.csv"))?.into_deserialize())
}

/// Validation targets 990..=1040. The first 11 supply history for t = 1001.
fn explorer(rows: &[Reading], scores: &[f64]) -> Result<String> {
    let mut readings = Vec::new();
    let mut network = Vec::new();
    for t in 990..=1040 {
        let row = &rows[t];
        let minute = 14 * 60 + 20 + (t - 990) * 10;
        let clock = format!("{:02}:{:02}", minute / 60, minute % 60);
        ensure!(row.target_time == format!("2016-04-22 {clock}:00"));
        readings.push((clock, row.appliances_wh));
        if t >= 1001 {
            let origin = &rows[t - 6];
            ensure!(row.origin_time == origin.target_time && row.now_wh == origin.appliances_wh);
            let sum: f64 = rows[t - 11..=t - 6]
                .iter()
                .map(|r| f64::from(r.appliances_wh))
                .sum();
            ensure!((sum / 6.0 - row.mean_hour_wh).abs() < 1e-9);
            ensure!(scores[t].is_finite() && scores[t] >= 0.0);
            network.push(scores[t]);
        }
    }
    ensure!(rows[1011].appliances_wh == 870 && rows[1017].now_wh == 870);
    let data = serde_json::json!({"first": 990, "readings": readings, "network": network});
    Ok(format!("{data}\n"))
}

#[derive(Default, Clone, Copy)]
struct Errors {
    n: usize,
    squared: f64,
    absolute: f64,
}

impl Errors {
    fn add(&mut self, forecast: f64, y: f64) {
        let error = forecast - y;
        self.n += 1;
        self.squared += error * error;
        self.absolute += error.abs();
    }

    fn scores(self) -> (f64, f64) {
        (
            (self.squared / self.n as f64).sqrt(),
            self.absolute / self.n as f64,
        )
    }
}

type Slices = [[Errors; 6]; 3];

fn slices(rows: &[Reading], mean: f64, model: &[f64]) -> Slices {
    let mut errors = Slices::default();
    for (r, &p) in rows.iter().zip(model) {
        let forecasts = [
            f64::from(r.now_wh),
            f64::from(r.day_ago_wh),
            f64::from(r.week_ago_wh),
            mean,
            r.mean_hour_wh,
            p,
        ];
        for group in [0, if r.appliances_wh >= 200 { 1 } else { 2 }] {
            for (loss, value) in errors[group].iter_mut().zip(forecasts) {
                loss.add(value, r.appliances_wh.into());
            }
        }
    }
    errors
}

fn lesson(dir: &Path, scores: &Slices) -> Result<()> {
    let file = dir.join("energy-slices.csv");
    ensure!(digest(&file)? == "44dde274b7f3f3ca87ecef92f0d9192408509c17512651e8035d2166a4fe4732");
    let mut csv = csv::Reader::from_path(file)?;
    let mut records = csv.deserialize::<(String, String, usize, f64, f64)>();
    for (group, errors) in ["All", "≥ 200 Wh", "< 200 Wh"].into_iter().zip(scores) {
        for (rule, loss) in RULES.into_iter().zip(errors) {
            let (slice, method, n, rmse, mae) =
                records.next().context("missing lesson score")??;
            let (r, m) = loss.scores();
            ensure!(
                slice == group
                    && method == rule
                    && loss.n == n
                    && (rmse - r).abs() < 1e-9
                    && (mae - m).abs() < 1e-9,
                "lesson score changed: {group}/{rule}"
            );
        }
    }
    ensure!(records.next().is_none());
    Ok(())
}

fn rule_table(
    validation: &Slices,
    test: &Slices,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let mut scores = String::from(
        "| Forecast | Val. RMSE ↓ | Val. MAE ↓ | Test RMSE ↓ | Test MAE ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut rmse = vec![];
    let mut mae = vec![];
    for (label, results) in [("Validation", validation), ("Test", test)] {
        let mut r = Group {
            title: label,
            bars: vec![],
        };
        let mut m = Group {
            title: label,
            bars: vec![],
        };
        for (name, value) in [
            "Last",
            "Day ago",
            "Week ago",
            "Train mean",
            "Last six",
            "Network",
        ]
        .into_iter()
        .zip(results[0])
        {
            let (x, y) = value.scores();
            r.bars.push((name, x));
            m.bars.push((name, y));
        }
        rmse.push(r);
        mae.push(m);
    }
    for (i, name) in RULES.into_iter().enumerate() {
        let (r, m) = validation[0][i].scores();
        let (tr, tm) = test[0][i].scores();
        writeln!(scores, "| {name} | {r:.2} | {m:.2} | {tr:.2} | {tm:.2} |")?;
    }
    generated("design/energy-rules.md", &scores, write)?;
    let mut spikes = String::from(
        "| Observed reading | Rows | Last MAE ↓ | Last six MAE ↓ | Network MAE ↓ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    for (label, split) in [("Validation", validation), ("Test", test)] {
        for (group, row) in ["Below 200 Wh", "At least 200 Wh"]
            .into_iter()
            .zip([split[2], split[1]])
        {
            writeln!(
                spikes,
                "| {label} · {group} | {} | {:.2} | {:.2} | {:.2} |",
                row[0].n,
                row[0].scores().1,
                row[4].scores().1,
                row[5].scores().1
            )?;
        }
    }
    generated("design/energy-spikes.md", &spikes, write)?;
    let by_level = [
        ("Below 200 Wh · 2,766 readings", &test[2]),
        ("At least 200 Wh · 258 readings", &test[1]),
    ]
    .map(|(title, row)| Group {
        title,
        bars: vec![
            ("Last", row[0].scores().1),
            ("Last six", row[4].scores().1),
            ("Network", row[5].scores().1),
        ],
    });
    ensure!(test[1][0].n == 258 && test[2][0].n == 2766);
    let scope = "3,024 targets per split · network seed 42";
    Ok(vec![
        (
            "energy-rules-rmse",
            panel("RMSE (Wh)", scope, false, 2, &rmse)?,
        ),
        (
            "energy-rules-mae",
            panel("MAE (Wh)", scope, false, 2, &mae)?,
        ),
        (
            "energy-spikes",
            panel(
                "MAE (Wh)",
                "Test · by observed reading · seed 42",
                false,
                2,
                &by_level,
            )?,
        ),
    ])
}

/// Each week holds 1,008 consecutive target times. Average each seed's
/// absolute error, never its prediction, so this is not an ensemble.
fn drift(
    predictions: &Predictions,
    validation: &[Reading],
    test: &[Reading],
    write: bool,
) -> Result<String> {
    let mut limits = [(f32::INFINITY, f32::NEG_INFINITY); 10];
    for row in readings("train")? {
        for ((lo, hi), x) in limits.iter_mut().zip(row?.inputs()) {
            *lo = lo.min(x);
            *hi = hi.max(x);
        }
    }
    let mut table = String::from(
        "| Period | Rows | Outside | ≥200 Wh | Networks MAE ↓ | Trees MAE ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut weeks = vec![];
    for (split, rows, expected) in [("validation", validation, 229), ("test", test, 1861)] {
        let outside: Vec<bool> = rows
            .iter()
            .map(|r| {
                r.inputs()
                    .into_iter()
                    .zip(limits)
                    .any(|(x, (lo, hi))| x < lo || x > hi)
            })
            .collect();
        ensure!(outside.iter().filter(|&&v| v).count() == expected);
        let mut record = |label: &str, include: &dyn Fn(usize) -> bool| -> Result<[f64; 2]> {
            let (mut network, mut trees) = (Errors::default(), Errors::default());
            let (mut beyond, mut high) = (0, 0);
            for (i, r) in rows.iter().enumerate().filter(|(i, _)| include(*i)) {
                beyond += usize::from(outside[i]);
                high += usize::from(r.appliances_wh >= 200);
                let y = f64::from(r.appliances_wh);
                for trace in &predictions.networks {
                    network.add(trace.predictions[split][i], y);
                }
                trees.add(predictions.trees.predictions[split][i], y);
            }
            ensure!(trees.n > 0 && network.n == trees.n * 3);
            let [net, tree] = [network, trees].map(|v| v.scores().1);
            writeln!(
                table,
                "| {label} | {} | {beyond} | {high} | {net:.2} | {tree:.2} |",
                trees.n
            )?;
            Ok([net, tree])
        };
        if split == "validation" {
            record("Validation", &|_| true)?;
        } else {
            record("Test", &|_| true)?;
            for (week, label) in ["Test · week 1", "Test · week 2", "Test · week 3"]
                .into_iter()
                .enumerate()
            {
                let [net, tree] = record(label, &|i| i / 1008 == week)?;
                weeks.push(Group {
                    title: label,
                    bars: vec![("Networks", net), ("XGBoost", tree)],
                });
            }
            record("Test · in range", &|i| !outside[i])?;
            record("Test · outside", &|i| outside[i])?;
        }
    }
    generated("design/energy-drift.md", &table, write)?;
    panel(
        "MAE (Wh)",
        "1,008 targets per week · mean of 3 seeds",
        false,
        2,
        &weeks,
    )
}

pub(super) fn figures(
    dir: &Path,
    data: &Value,
    p: &Predictions,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let validation = readings("validation")?.collect::<csv::Result<Vec<_>>>()?;
    let test = readings("test")?.collect::<csv::Result<Vec<_>>>()?;
    let forecasts = &p.networks[0].predictions;
    let file = dir.join("energy-validation.csv");
    ensure!(digest(&file)? == "e0a3d25c44ceaaa79170b724cf2548bd216f8e94f088ef1215defd2ef5d2b9e4");
    let mut output = csv::Reader::from_path(file)?;
    ensure!(output.headers()?.iter().eq(["prediction"]));
    let scores = output
        .deserialize::<f64>()
        .collect::<csv::Result<Vec<_>>>()?;
    ensure!(
        validation.len() == 3024 && test.len() == 3024 && scores == forecasts["validation"],
        "lesson 23 predictions differ from seed 42"
    );
    let mean = number(&data["profile"]["target"]["mean"])?;
    let val_scores = slices(&validation, mean, &scores);
    let test_scores = slices(&test, mean, &forecasts["test"]);
    lesson(dir, &val_scores)?;
    generated(
        "design/energy-view.json",
        &explorer(&validation, &scores)?,
        write,
    )?;
    let mut charts = rule_table(&val_scores, &test_scores, write)?;
    charts.push(("energy-weeks", drift(p, &validation, &test, write)?));
    Ok(charts)
}
