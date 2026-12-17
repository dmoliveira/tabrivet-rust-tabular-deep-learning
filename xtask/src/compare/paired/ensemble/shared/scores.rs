//! Compare predictions in the original units. The saved SDK validation score
//! selects the epoch; the earlier study's export convention selects a design.
use super::{
    COMPARISONS, Csvs, Decisions, Experiment, StudyCase, exports, inputs,
    quality::{number, row_changes, score},
};
use crate::compare::paired::{fit::Plan, fixtures};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn check_mean(classes: usize, members: &[impl AsRef<[f64]>; 3], actual: &[f64]) -> Result<()> {
    let expected = exports::mean_predictions(classes, members);
    ensure!(
        expected
            .iter()
            .map(|v| v.to_bits())
            .eq(actual.iter().map(|v| v.to_bits())),
        "prediction differs from ordered member mean"
    );
    Ok(())
}

// Exact integer comparison: a reduction of precisely 40% qualifies.
fn storage(before: u64, after: u64) -> bool {
    5 * u128::from(after) <= 3 * u128::from(before)
}

fn quality_gate(storage_goal: bool, [a, b]: [f64; 2], [x, y]: [f64; 2]) -> bool {
    if storage_goal {
        x <= 1.01 * a && y <= 1.01 * b
    } else {
        x <= 0.99 * a && y <= b
    }
}

impl StudyCase {
    pub(super) fn scores(&self, split: &str, csvs: &Csvs) -> Result<(Value, Decisions)> {
        let ex = &self.independent;
        let d = ex.dataset;
        let (_, labels) = inputs(&d.source(), split == "test", d.target())?;
        let y = &labels[split];
        let rows = y.values.len();
        let k = d.classes();
        let primary = d.primary();
        let secondary = d.secondary();
        let mut predictions = BTreeMap::new();
        let mut metrics = json!({});
        for (&name, bytes) in csvs {
            let p = exports::predictions(bytes, rows, k)?;
            let selected = match name {
                "S" => Some(&ex.fits[0]),
                "I7" => Some(&ex.fits[1]),
                "I123" => Some(&ex.fits[2]),
                _ => None,
            };
            metrics[name] = score(d, y, &p, selected.filter(|_| split == "validation"))?;
            predictions.insert(name, p);
        }
        if split == "validation" {
            // The SDK uses f32 labels, no probability renormalization, and
            // a 1e-15 floor when evaluating a probability mean.
            let p = &predictions["H"];
            let selected = if k == 0 {
                number(&fixtures::score(&y.values, p, k)?, primary)?
            } else {
                y.values
                    .iter()
                    .zip(p.chunks_exact(k + 1))
                    .map(|(&label, row)| -row[1 + label as usize].max(1e-15).ln())
                    .sum::<f64>()
                    / rows as f64
            };
            self.shared.check_loss(selected)?;
        }
        let mut individual = json!({});
        for (name, keys) in [("I", ["S", "I7", "I123"]), ("H", ["H0", "H1", "H2"])] {
            let members = keys.map(|key| &predictions[key]);
            check_mean(k, &members, &predictions[name])
                .with_context(|| format!("{d:?} {split} {name}"))?;
            for metric in [primary, secondary] {
                let [a, b, c] = keys.map(|key| number(&metrics[key], metric));
                individual[name][metric] = json!((a? + b? + c?) / 3.);
            }
        }
        let mut decisions = Decisions::new();
        let mut comparisons = json!({});
        for (key, base, candidate) in COMPARISONS {
            let losses = |name: &str| -> Result<_> {
                Ok([
                    number(&metrics[name], primary)?,
                    number(&metrics[name], secondary)?,
                ])
            };
            let before = losses(base)?;
            let after = losses(candidate)?;
            let quality = quality_gate(base == "I", before, after);
            let passes = quality && (base != "I" || self.storage_gate());
            decisions.insert(key.to_owned(), passes);
            let mut delta = json!({});
            for metric in metrics[base].as_object().context("metrics")?.keys() {
                delta[metric] =
                    json!(number(&metrics[candidate], metric)? - number(&metrics[base], metric)?);
            }
            let percent =
                |i: usize| (before[i] > 0.).then(|| 100. * (after[i] - before[i]) / before[i]);
            let ([lower, equal, higher], _) =
                row_changes(y, k + 1, &predictions[base], &predictions[candidate]);
            comparisons[key] = json!({
                "primary_percent":percent(0), "secondary_percent":percent(1), "delta":delta,
                "quality_passes":quality, "passes":passes,
                "rows":{"lower":lower,"equal":equal,"higher":higher}
            });
        }
        if split == "validation" {
            ensure!(
                ex.selected_mean.native == decisions["I_vs_S"],
                "independent choices disagree"
            );
        }
        Ok((
            json!({"rows":rows,"metrics":metrics, "mean_member_losses":individual,
            "comparisons":comparisons}),
            decisions,
        ))
    }

    fn independent_bytes(&self) -> u64 {
        self.independent.fits.iter().map(|f| f.model_bytes).sum()
    }

    pub(super) fn storage_gate(&self) -> bool {
        storage(self.independent_bytes(), self.shared.model_bytes)
    }

    pub(super) fn costs(&self) -> Result<Value> {
        let ex = &self.independent;
        let train = ex.design.splits["train"].rows;
        let mut result = json!({});
        for (name, fits) in [
            ("S", &ex.fits[..1]),
            ("I", &ex.fits[..]),
            ("H", std::slice::from_ref(&self.shared)),
        ] {
            let mut peak = Some(0);
            let mut records = Vec::new();
            for f in fits {
                peak = peak.zip(f.process.peak_rss_bytes).map(|(a, b)| a.max(b));
                let batch: usize = serde_json::from_value(f.settings["batch_size"].clone())?;
                let epochs = f.validation_loss.len();
                records.push(json!({"seed":f.case.seed(), "selected_epoch":f.selected,
                    "epochs":epochs, "updates":epochs*train.div_ceil(batch),
                    "model_bytes":f.model_bytes,"process":f.process}));
            }
            let bytes: u64 = fits.iter().map(|f| f.model_bytes).sum();
            let wall: f64 = fits.iter().map(|f| f.process.wall_seconds).sum();
            result[name] = json!({"fits":records,"best_bytes":bytes,
                "parameters":parameters(ex, name=="H")?*fits.len(), "fit_wall_ms":wall*1000.,
                "fit_peak_bytes":peak, "fit_peak_mib":peak.map(|v| v as f64 / 1_048_576.)});
        }
        result["storage_gate"] = json!(self.storage_gate());
        result["storage_reduction_percent"] =
            json!(100. * (1. - self.shared.model_bytes as f64 / self.independent_bytes() as f64));
        Ok(result)
    }
}

pub(super) fn parameters(ex: &Experiment, shared: bool) -> Result<usize> {
    parameter_count(ex.dataset, &ex.design.profile, shared)
}

pub(super) fn parameter_count(d: super::Dataset, profile: &Value, shared: bool) -> Result<usize> {
    let model = &profile["model"];
    let w: usize = serde_json::from_value(model["width"].clone())?;
    let b: usize = serde_json::from_value(model["blocks"].clone())?;
    let x = d.channels();
    let outputs = match d.classes() {
        0 | 2 => 1,
        n => n,
    };
    let head = (w + 1) * outputs;
    Ok((x + 1) * w + b * (w + 1) * w + if shared { 3 * (x + head) } else { head })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_and_quality_have_separate_inclusive_cutoffs() {
        assert!(storage(100, 60));
        assert!(!storage(101, 61));
        assert!(quality_gate(true, [1., 2.], [1.01, 2.02]));
        assert!(!quality_gate(true, [1., 2.], [0.8, 2.021]));
        assert!(quality_gate(false, [1., 2.], [0.99, 2.]));
        assert!(!quality_gate(false, [1., 2.], [0.991, 1.]));
        assert!(!quality_gate(false, [1., 2.], [0.98, 2.001]));
    }

    #[test]
    fn exact_order_and_smallest_class_on_ties() {
        let rows = [vec![1e18], vec![-1e18], vec![3.]];
        assert!(check_mean(0, &rows, &[1.]).is_ok());
        assert!(check_mean(0, &rows, &[0.]).is_err());
        let binary = [vec![0., 1., 0.], vec![1., 0., 1.], vec![0., 0.5, 0.5]];
        assert!(check_mean(2, &binary, &[0., 0.5, 0.5]).is_ok());
        assert!(check_mean(2, &binary, &[1., 0.5, 0.5]).is_err());
    }
}
