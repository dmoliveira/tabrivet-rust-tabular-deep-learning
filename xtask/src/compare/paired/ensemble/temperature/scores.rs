//! Independent replay from the exact exported decimals. Shortlists and
//! binary queues rank the original means, including after saturation.
use super::{Output, predictions, sha256};
use crate::compare::paired::binary;
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};

const EPS: f64 = 1e-12;

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Scores {
    pub log_loss: f64,
    pub brier_score: f64,
    pub accuracy: f64,
    pub ece: f64,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Pair {
    pub raw: Scores,
    pub scaled: Scores,
}

impl Scores {
    fn mean(rows: &[Self; 3]) -> Self {
        let mean = |f: fn(&Self) -> f64| rows.iter().map(f).sum::<f64>() / 3.;
        Self {
            log_loss: mean(|s| s.log_loss),
            brier_score: mean(|s| s.brier_score),
            accuracy: mean(|s| s.accuracy),
            ece: mean(|s| s.ece),
        }
    }
}

pub(super) fn decision(seeds: [Pair; 3]) -> Value {
    let raw = Scores::mean(&seeds.map(|s| s.raw));
    let scaled = Scores::mean(&seeds.map(|s| s.scaled));
    let wins = seeds
        .iter()
        .filter(|s| s.scaled.log_loss < s.raw.log_loss)
        .count();
    let improves = scaled.log_loss <= 0.99 * raw.log_loss
        && wins >= 2
        && scaled.brier_score <= raw.brier_score;
    json!({"raw":raw, "scaled":scaled, "wins":wins, "rankings_unchanged":true,
        "log_loss_drop_percent": (raw.log_loss > 0.).then(|| 100. * (1. - scaled.log_loss / raw.log_loss)),
        "improves":improves})
}

pub(super) fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, x)| b.get(k).is_some_and(|y| same(x, y)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same(x, y))
        }
        (Value::Number(a), Value::Number(b)) if a.is_f64() && b.is_f64() => {
            (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() <= EPS
        }
        _ => a == b,
    }
}

fn queue(report: &mut Value, mut entries: Vec<(f64, usize)>) {
    let (r, wins, credit) = binary::ranked(entries.clone());
    let n = r.positives as f64;
    let prevalence = n / r.rows as f64;
    report["roc_auc"] = json!(wins / (n * (r.rows - r.positives) as f64));
    report["average_precision"] = json!(credit / n);
    entries.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let budgets =
        [10, 25, 50].map(|percent| {
            let b = &r.budgets[percent - 1];
            let threshold = entries[b.reviewed - 1].0;
            let start = entries.partition_point(|x| x.0 > threshold);
            let end = entries.partition_point(|x| x.0 >= threshold);
            let tie = (end > b.reviewed).then(|| json!({
            "rows":end-start,"positives":entries[start..end].iter().map(|x| x.1).sum::<usize>(),
            "taken":b.reviewed-start
        }));
            let precision = b.mean / b.reviewed as f64;
            json!({"percent":percent, "reviewed":b.reviewed, "expected_positives":b.mean,
            "min_positives":b.min, "max_positives":b.max,"precision":precision,
            "recall":b.mean/n, "lift":precision/prevalence, "tie":tie})
        });
    report["review"] =
        json!({"rows":r.rows, "positives":r.positives, "prevalence":prevalence, "budgets":budgets});
}

struct Replay {
    scores: Scores,
    report: Value,
    ranks: String,
}

fn check_row(row: &[f64], best: usize) -> Result<()> {
    let p = &row[1..];
    ensure!(
        best < p.len()
            && row[0] == best as f64
            && p[best] <= 1.
            && p.iter().all(|x| (0.0..=p[best]).contains(x))
            && (p.iter().sum::<f64>() - 1.).abs() <= EPS,
        "invalid probabilities or class ID"
    );
    Ok(())
}

// Member and selection CSVs have no sidecar. Only the scaled export may
// preserve a higher class ID when rounding creates a tie.
pub(in crate::compare::paired::ensemble) fn check_raw(values: &[f64], k: usize) -> Result<()> {
    for row in values.chunks_exact(k + 1) {
        let best = (1..k).fold(0, |i, j| if row[j + 1] > row[i + 1] { j } else { i });
        check_row(row, best)?;
    }
    Ok(())
}

fn score(y: &[usize], k: usize, raw: &[f64], values: &[f64]) -> Result<Replay> {
    let n = y.len() as f64;
    let mut ranks = csv::WriterBuilder::new()
        .has_headers(false)
        .from_writer(Vec::new());
    ranks.write_record(
        (1..=k).flat_map(|i| [format!("class_rank_{i}"), format!("probability_rank_{i}")]),
    )?;
    let mut confusion = vec![vec![0usize; k]; k];
    let mut hits = vec![0usize; k];
    let mut bands = [(0usize, 0usize, 0.); 10];
    let (mut loss, mut squared) = (0., 0.);
    let mut order: Vec<_> = (0..k).collect();
    let mut ranked = Vec::with_capacity(k);
    let mut entries = Vec::new();
    for ((a, b), &label) in raw
        .chunks_exact(k + 1)
        .zip(values.chunks_exact(k + 1))
        .zip(y)
    {
        let (p, q) = (&a[1..], &b[1..]);
        order.sort_unstable_by(|&i, &j| p[j].total_cmp(&p[i]).then(i.cmp(&j)));
        let best = order[0];
        check_row(b, best)?;
        ranked.clear();
        ranked.extend(order.iter().map(|&i| (i, q[i])));
        ranks.serialize(&ranked)?;
        confusion[label][best] += 1;
        for (i, &j) in order.iter().enumerate() {
            if j == label {
                for count in &mut hits[i..] {
                    *count += 1;
                }
            }
        }
        let band = &mut bands[((10. * q[best]) as usize).min(9)];
        band.0 += 1;
        band.1 += usize::from(best == label);
        band.2 += q[best];
        loss -= q[label].max(1e-15).ln();
        for (j, &prob) in q.iter().enumerate().skip(usize::from(k == 2)) {
            squared += (prob - f64::from(j == label)).powi(2);
        }
        if k == 2 {
            entries.push((p[1], label));
        }
    }
    let mut gap = 0.;
    let bins: Vec<_> = bands
        .into_iter()
        .enumerate()
        .filter(|(_, b)| b.0 > 0)
        .map(|(i, (rows, correct, sum))| {
            gap += (sum - correct as f64).abs();
            json!({"lower":i as f64/10., "upper":(i+1) as f64/10., "rows":rows,
                "mean_confidence":sum/rows as f64, "accuracy":correct as f64/rows as f64})
        })
        .collect();
    let scores = Scores {
        log_loss: loss / n,
        brier_score: squared / n,
        accuracy: hits[0] as f64 / n,
        ece: gap / n,
    };
    let (mut recall, mut f1_sum) = (0., 0.);
    let mut per_class = Vec::new();
    for i in 0..k {
        let support: usize = confusion[i].iter().sum();
        ensure!(support > 0, "missing label on pinned split");
        let predicted: usize = confusion.iter().map(|row| row[i]).sum();
        let correct = confusion[i][i] as f64;
        let f1 = 2. * correct / (predicted + support) as f64;
        f1_sum += f1;
        recall += correct / support as f64;
        per_class.push(json!({"class":i,"support":support,"predicted":predicted,"f1":f1,
            "precision":(predicted>0).then(|| correct/predicted as f64), "recall":correct/support as f64}));
    }
    let top: Vec<_> = hits
        .into_iter()
        .enumerate()
        .map(|(i, count)| json!({"k":i+1,"hits":count,"accuracy":count as f64/n}))
        .collect();
    let mut report = json!({"kind":"classification","rows":y.len(),"log_loss":scores.log_loss,
        "accuracy":scores.accuracy,"macro_f1":f1_sum/k as f64, "balanced_accuracy":recall/k as f64,
        "brier_score":scores.brier_score,"expected_calibration_error":scores.ece,"confidence_bins":bins,
        "top_k_accuracy":top,"per_class":per_class,"confusion_matrix":confusion,
        "roc_auc":null,"average_precision":null});
    if k == 2 {
        queue(&mut report, entries);
    }
    let ranks = sha256(ranks.into_inner()?.as_slice())?;
    Ok(Replay {
        scores,
        report,
        ranks,
    })
}

pub(super) fn selected(text: &str, y: &[usize], classes: usize) -> Result<f64> {
    let values = predictions::predictions(text.as_bytes(), y.len(), classes)?;
    check_raw(&values, classes)?;
    let loss = values
        .chunks_exact(classes + 1)
        .zip(y)
        .map(|(row, &class)| -row[1 + class].max(1e-15).ln())
        .sum::<f64>();
    Ok(loss / y.len() as f64)
}

// No production optimizer involved. With supported true classes, the
// inverse-temperature objective is convex. Bound suboptimality by bracketing
// a zero of its derivative independently of the fitted temperature.
fn optimum(raw: &[f64], y: &[usize], k: usize, t: f64, pair: Pair) -> Result<()> {
    let eval = |beta: f64| {
        let (mut loss, mut derivative, mut reported) = (0., 0., 0.);
        for (row, &label) in raw.chunks_exact(k + 1).zip(y) {
            let p = &row[1..];
            if p[label] == 0. {
                reported -= 1e-15_f64.ln();
                continue;
            }
            let (mut z, mut slope) = (0., 0.);
            for &v in p.iter().filter(|&&v| v > 0.) {
                let w = v.powf(beta);
                z += w;
                slope += w * v.ln();
            }
            loss += z.ln() - beta * p[label].ln();
            derivative += slope / z - p[label].ln();
            reported -= (p[label].powf(beta) / z).max(1e-15).ln();
        }
        (loss / y.len() as f64, derivative, reported / y.len() as f64)
    };
    let (mut lo, mut hi) = (0.25_f64, 4.);
    for _ in 0..48 {
        let mid = lo.midpoint(hi);
        if eval(mid).1 < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (minimum, _, floored) = eval(lo.midpoint(hi));
    if t == 1. {
        ensure!(pair.raw.log_loss <= floored + EPS, "unjustified identity");
    } else {
        ensure!(
            pair.scaled.log_loss < pair.raw.log_loss && eval(t.recip()).0 <= minimum + EPS,
            "temperature misses the calibration minimum"
        );
    }
    Ok(())
}

pub(super) fn check_power(raw: &[f64], scaled: &[f64], k: usize, t: f64) -> Result<()> {
    ensure!(raw.len() == scaled.len() && raw.len().is_multiple_of(k + 1));
    for (p, q) in raw.chunks_exact(k + 1).zip(scaled.chunks_exact(k + 1)) {
        check_row(q, p[0] as usize)?;
        let sum = p[1..].iter().map(|x| x.powf(t.recip())).sum::<f64>();
        for (&x, &z) in p[1..].iter().zip(&q[1..]) {
            ensure!(
                (x.powf(t.recip()) / sum - z).abs() <= EPS && (x != 0. || z == 0.),
                "wrong power of mean probability"
            );
        }
    }
    Ok(())
}

pub(super) fn verify(
    output: &Output,
    y: &[usize],
    k: usize,
    t: f64,
    calibration: bool,
) -> Result<Pair> {
    let raw = predictions::predictions(output.raw.as_bytes(), y.len(), k)?;
    let scaled = predictions::predictions(output.scaled.as_bytes(), y.len(), k)?;
    let a = score(y, k, &raw, &raw)?;
    let b = score(y, k, &raw, &scaled)?;
    check_power(&raw, &scaled, k, t)?;
    ensure!(
        t != 1. || output.raw == output.scaled,
        "identity changed output"
    );
    ensure!(
        output.ranks == [a.ranks, b.ranks],
        "full shortlist mismatch"
    );
    ensure!(same(&a.report, &output.reports[0]), "different Raw report");
    let pair = Pair {
        raw: a.scores,
        scaled: b.scores,
    };
    if calibration {
        ensure!(
            output.reports[1].is_null(),
            "reused calibration rows for evaluation"
        );
        optimum(&raw, y, k, t, pair)?;
    } else {
        ensure!(
            same(&b.report, &output.reports[1]),
            "different Scaled report"
        );
    }
    Ok(pair)
}

// scikit-learn 1.8 reconstructs p0 from the binary positive response
// and shifts each probability by epsilon before taking logs.
pub(super) fn reference(output: &Output, y: &[usize], k: usize, t: f64) -> Result<(Scores, f64)> {
    let mut rows = predictions::predictions(output.raw.as_bytes(), y.len(), k)?;
    let scaled = predictions::predictions(output.scaled.as_bytes(), y.len(), k)?;
    let mut delta = 0.0_f64;
    for (r, native) in rows.chunks_exact_mut(k + 1).zip(scaled.chunks_exact(k + 1)) {
        let p = &mut r[1..];
        if k == 2 {
            p[0] = 1. - p[1];
        }
        for x in p.iter_mut() {
            *x = (*x + 1e-12).ln() / t;
        }
        let peak = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.;
        for x in p.iter_mut() {
            *x = (*x - peak).exp();
            total += *x;
        }
        let mut best = 0;
        for i in 0..k {
            p[i] /= total;
            if p[i] > p[best] {
                best = i;
            }
            delta = delta.max((p[i] - native[1 + i]).abs());
        }
        r[0] = best as f64;
    }
    Ok((score(y, k, &rows, &rows)?.scores, delta))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_quality_rule_needs_two_wins_and_a_nonincreasing_brier() {
        let raw = Scores {
            log_loss: 1.,
            brier_score: 0.1,
            accuracy: 0.8,
            ece: 0.03,
        };
        let pair = |loss, brier| Pair {
            raw,
            scaled: Scores {
                log_loss: loss,
                brier_score: brier,
                ..raw
            },
        };
        let neutral = pair(1., 0.1);
        let better = pair(0.98, 0.1);
        assert_eq!(decision([better, better, neutral])["improves"], true);
        assert_eq!(
            decision([pair(0.8, 0.1), neutral, neutral])["improves"],
            false
        );
        assert_eq!(
            decision([better, better, pair(1., 0.101)])["improves"],
            false
        );
        assert_eq!(decision([pair(0.991, 0.09); 3])["improves"], false);
        assert_eq!(decision([pair(0.99, 0.1); 3])["improves"], true);
    }

    #[test]
    fn scaled_rounding_keeps_raw_class_order_and_untied_review_cutoffs() -> Result<()> {
        // All the displayed positives round to one after sharpening. Five
        // negatives sit at the back, not at a tied review boundary.
        let labels: Vec<_> = (0..20).map(|i| usize::from(i >= 5)).collect();
        let mut raw = Vec::new();
        for i in 0..20 {
            let tail = (20 - i) as f64 * 1e-8;
            raw.extend([1., tail, 1. - tail]);
        }
        let scaled = [1., 0., 1.].repeat(20);
        let replay = score(&labels, 2, &raw, &scaled)?;
        assert_eq!(replay.report["roc_auc"], 1.);
        let queue = &replay.report["review"]["budgets"][2];
        assert_eq!(queue["expected_positives"], 10.);
        assert!(queue["tie"].is_null());
        assert!(check_raw(&[1., 0.5, 0.5], 2).is_err());
        assert!(check_raw(&[0., 1. + 1e-14, 0.], 2).is_err());
        Ok(())
    }
}
