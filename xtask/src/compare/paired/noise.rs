//! Airfoil Self-Noise: a sweep stays together even when it has more bands
//! than its neighbors. Selection uses row RMSE, not the secondary group score.
use super::{SEEDS, Suite};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub(crate) const GRID: Suite = Suite {
    name: "noise-grid",
    audited: "d38331ff21572464509b26d8d835d985562f8b3cf44e8961b9e6a0bef2f3ef91",
    cases: &[
        ("airfoil", "raw.yaml", 0),
        ("airfoil", "regression.yaml", 0),
        ("airfoil", "scaled.yaml", 0),
        ("airfoil", "curve.yaml", 0),
    ],
};

pub(crate) const PAIRED: Suite = Suite {
    name: "noise",
    audited: "240d94194f104688e0f268530c5888ee0742f97cb001e14396d5397d49f23e7b",
    cases: &[GRID.cases[0], GRID.cases[1]],
};

pub(in crate::compare) struct Sweeps {
    pub rows: Vec<[f64; 12]>,
    // First-appearance order matches the editable notebook.
    pub groups: Vec<Vec<usize>>,
}

impl Sweeps {
    pub fn read(bytes: &[u8], split: &str) -> Result<Self> {
        let mut reader = csv::Reader::from_reader(bytes);
        ensure!(reader.headers()?.iter().take(6).eq([
            "frequency_hz",
            "angle_deg",
            "chord_m",
            "velocity_m_s",
            "displacement_m",
            "scaled_spl_db"
        ]));
        let rows: Vec<[f64; 12]> = reader.deserialize().collect::<csv::Result<_>>()?;
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut unique = BTreeSet::new();
        for (i, r) in rows.iter().enumerate() {
            ensure!(r.iter().all(|v| v.is_finite()) && r[0] > 0.);
            ensure!(
                unique.insert([r[0], r[1], r[2], r[3], r[4]].map(f64::to_bits)),
                "duplicate frequency within sweep"
            );
            match groups.iter_mut().find(|ids| rows[ids[0]][1..5] == r[1..5]) {
                Some(ids) => ids.push(i),
                None => groups.push(vec![i]),
            }
        }
        let expected = match split {
            "train" => (887, 64),
            "validation" => (307, 21),
            "test" => (309, 21),
            _ => anyhow::bail!("unknown airfoil split"),
        };
        ensure!(
            (rows.len(), groups.len()) == expected,
            "unexpected {split} sweeps"
        );
        for g in &mut groups {
            g.sort_by(|&a, &b| rows[a][0].total_cmp(&rows[b][0]));
        }
        Ok(Self { rows, groups })
    }

    pub(super) fn disjoint(&self, other: &Self) -> bool {
        self.groups.iter().all(|a| {
            other
                .groups
                .iter()
                .all(|b| self.rows[a[0]][1..5] != other.rows[b[0]][1..5])
        })
    }

    // Both workers fit the same f32 labels. Measure exported predictions
    // against the original decimal dB readings, as in lesson 28.
    pub(super) fn score(&self, p: &[f64]) -> Result<Value> {
        ensure!(p.len() == self.rows.len() && p.iter().all(|v| v.is_finite()));
        let errors: Vec<_> = self
            .rows
            .iter()
            .zip(p)
            .map(|(row, pred)| pred - row[5])
            .collect();
        let n = p.len() as f64;
        let rmse = (errors.iter().map(|e| e * e).sum::<f64>() / n).sqrt();
        let mae = errors.iter().map(|e| e.abs()).sum::<f64>() / n;
        let mean = self
            .groups
            .iter()
            .map(|ids| ids.iter().map(|&i| errors[i].powi(2)).sum::<f64>() / ids.len() as f64)
            .sum::<f64>()
            / self.groups.len() as f64;
        ensure!(rmse.is_finite() && mean.is_finite());
        Ok(json!({"rmse":rmse,"mae":mae,"sweep_rmse":mean.sqrt()}))
    }
}

pub(in crate::compare) fn mean(data: &Value, method: &str, split: &str, key: &str) -> Result<f64> {
    let fits = data["fits"].as_array().context("missing fits")?;
    ensure!(fits.len() == SEEDS.len());
    let mut sum = 0.;
    for fit in fits {
        sum += fit[method]["scores"][split][key]
            .as_f64()
            .context("missing airfoil metric")?;
    }
    Ok(sum / fits.len() as f64)
}

pub(super) fn print(study: &Value, grid: bool) -> Result<()> {
    let designs = study["datasets"].as_array().context("missing recipes")?;
    println!("UCI Airfoil Self-Noise · means over {SEEDS:?} · errors in dB ↓");
    println!("Training: 887 rows · 64 sweeps. Validation: 307 rows · 21 sweeps.");
    if study["include_test"] == true {
        println!("Test: 309 rows · 21 sweeps.");
    }
    let mut best = (f64::INFINITY, "");
    for data in designs {
        let recipe = data["recipe"].as_str().context("missing recipe")?;
        let rmse = mean(data, "TabRivet", "validation", "rmse")?;
        if rmse < best.0 {
            best = (rmse, recipe);
        }
        for method in ["TabRivet", "XGBoost"] {
            if data["fits"][0][method].is_null() {
                continue;
            }
            let (time, scope) = if method == "TabRivet" {
                ("train_wall_seconds", "train")
            } else {
                ("fit_and_export_wall_seconds", "fit + export")
            };
            println!("{recipe} · {method}");
            for split in ["validation", "test"] {
                if data["inputs"][split].is_null() {
                    continue;
                }
                let value = |key| mean(data, method, split, key);
                println!(
                    "  {split}: RMSE {:.6} · MAE {:.6} · equal-sweep RMSE {:.6}",
                    value("rmse")?,
                    value("mae")?,
                    value("sweep_rmse")?
                );
            }
            for fit in data["fits"].as_array().context("missing fits")? {
                println!(
                    "  seed {} · {scope} {:.3} s · {} peak at fit",
                    fit["seed"],
                    fit[method][time].as_f64().context("missing time")?,
                    crate::ram_mib(&fit[method]["fit_peak_rss_bytes"])
                );
            }
        }
    }
    if grid {
        println!(
            "Mean validation row RMSE selects {} · deploy seed {}",
            best.1, SEEDS[0]
        );
    }
    Ok(())
}
