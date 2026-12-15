//! Grouped text metrics from exported probabilities, in frozen class and seed
//! order. The grouping unit is a story for News and a word bag for reviews.
use anyhow::{Result, ensure};
use serde_json::{Value, json};

fn group_sizes(labels: &[u8], stories: &[u16], classes: usize) -> Result<Vec<usize>> {
    ensure!(
        !labels.is_empty() && labels.len() == stories.len(),
        "expected aligned, nonempty labels and groups"
    );
    let mut sizes = Vec::new();
    for (i, (&label, &id)) in labels.iter().zip(stories).enumerate() {
        ensure!(usize::from(label) < classes, "invalid label at row {i}");
        let id = usize::from(id);
        ensure!(id <= sizes.len(), "out-of-order new group at row {i}");
        if id == sizes.len() {
            sizes.push(0);
        }
        sizes[id] += 1;
    }
    Ok(sizes)
}

fn loss(row: &[f64], label: u8, i: usize) -> Result<f64> {
    ensure!(
        row.iter().all(|p| (0.0..=1.0).contains(p))
            && (row.iter().sum::<f64>() - 1.0).abs() <= 1e-6,
        "invalid probability distribution at row {i}"
    );
    Ok(-row[usize::from(label)].max(1e-15).ln())
}

pub(in crate::compare) fn score<const N: usize>(
    labels: &[u8],
    stories: &[u16],
    probs: &[[f32; N]],
) -> Result<Value> {
    ensure!(probs.len() == labels.len(), "prediction count mismatch");
    report(labels, stories, |i| probs[i].map(f64::from))
}

pub(in crate::compare) fn baseline<const N: usize>(
    labels: &[u8],
    stories: &[u16],
    counts: [usize; N],
) -> Result<Value> {
    let total = counts.iter().sum::<usize>();
    ensure!(total > 0, "empty prior");
    let prior = counts.map(|n| n as f64 / total as f64);
    report(labels, stories, |_| prior)
}

fn report<const N: usize>(
    labels: &[u8],
    stories: &[u16],
    probabilities: impl Fn(usize) -> [f64; N],
) -> Result<Value> {
    let sizes = group_sizes(labels, stories, N)?;
    let mut sums = vec![0.0; sizes.len()];
    let mut total = 0.0;
    let mut confusion = vec![vec![0usize; N]; N];
    for (i, &label) in labels.iter().enumerate() {
        let row = probabilities(i);
        let nll = loss(&row, label, i)?;
        total += nll;
        sums[usize::from(stories[i])] += nll;
        let mut best = 0;
        for j in 1..N {
            if row[j] > row[best] {
                best = j;
            }
        }
        confusion[usize::from(label)][best] += 1;
    }
    let story_total: f64 = sums.iter().zip(&sizes).map(|(s, &n)| s / n as f64).sum();
    let class_support = confusion
        .iter()
        .map(|row| row.iter().sum::<usize>())
        .collect::<Vec<_>>();
    let mut correct = 0;
    let mut f1 = 0.0;
    for k in 0..N {
        correct += confusion[k][k];
        let predicted = confusion.iter().map(|row| row[k]).sum::<usize>();
        let denominator = class_support[k] + predicted;
        if denominator != 0 {
            f1 += 2.0 * confusion[k][k] as f64 / denominator as f64;
        }
    }
    Ok(json!({
        "support": labels.len(), "class_support": class_support, "stories": sizes.len(),
        "log_loss": total / labels.len() as f64, "story_log_loss": story_total / sizes.len() as f64,
        "accuracy": correct as f64 / labels.len() as f64, "macro_f1": f1 / N as f64,
        "confusion": confusion,
    }))
}

const REPS: usize = 20_000;
const STATE: u64 = 0x0035_9420_7123;

// SplitMix64; reject the incomplete final block before reducing modulo n.
fn draw(state: &mut u64, n: u64, limit: u64) -> usize {
    loop {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        if z < limit {
            return (z % n) as usize;
        }
    }
}

fn interval(mut values: Vec<f64>) -> [f64; 2] {
    values.sort_unstable_by(f64::total_cmp);
    [0.025, 0.975].map(|p| {
        let x = p * (values.len() - 1) as f64;
        let j = x as usize;
        values[j] + x.fract() * (values[j + 1] - values[j])
    })
}

#[derive(Default)]
struct Delta {
    rows: usize,
    headline_sum: f64,
    story_sum: f64,
}

impl Delta {
    fn add(&mut self, story: &Self) {
        self.rows += story.rows;
        self.headline_sum += story.headline_sum;
        self.story_sum += story.story_sum;
    }
}

/// Candidate minus reference, averaging losses (never probabilities) across seeds.
pub(in crate::compare) fn paired<const N: usize>(
    labels: &[u8],
    stories: &[u16],
    reference: &[Vec<[f32; N]>],
    candidate: &[Vec<[f32; N]>],
) -> Result<Value> {
    ensure!(
        reference.len() == 3 && candidate.len() == 3,
        "expected three seeds per side"
    );
    let sizes = group_sizes(labels, stories, N)?;
    let mut sums = vec![0.0; sizes.len()];
    for (a, b) in reference.iter().zip(candidate) {
        ensure!(
            a.len() == labels.len() && b.len() == labels.len(),
            "prediction count mismatch"
        );
        for (i, &label) in labels.iter().enumerate() {
            sums[usize::from(stories[i])] +=
                loss(&b[i].map(f64::from), label, i)? - loss(&a[i].map(f64::from), label, i)?;
        }
    }

    let mut total = Delta::default();
    let mut deltas = Vec::with_capacity(sizes.len());
    let (mut wins, mut ties, mut losses) = (0usize, 0usize, 0usize);
    for (rows, sum) in sizes.into_iter().zip(sums) {
        let sum = sum / 3.0;
        let mean = sum / rows as f64;
        // Opposing log losses can cancel to within a few ulps.
        if mean.abs() <= 1e-12 {
            ties += 1;
        } else if mean < 0.0 {
            wins += 1;
        } else {
            losses += 1;
        }
        let story = Delta {
            rows,
            headline_sum: sum,
            story_sum: mean,
        };
        total.add(&story);
        deltas.push(story);
    }

    // Reset per comparison. Both estimands use the same n whole-story draws;
    // the headline denominator varies with the sampled story sizes.
    let n = deltas.len() as u64;
    let limit = u64::MAX - u64::MAX % n;
    let mut state = STATE;
    let mut headlines = Vec::with_capacity(REPS);
    let mut equal = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let mut sample = Delta::default();
        for _ in 0..n {
            sample.add(&deltas[draw(&mut state, n, limit)]);
        }
        headlines.push(sample.headline_sum / sample.rows as f64);
        equal.push(sample.story_sum / n as f64);
    }
    Ok(json!({
        "support": labels.len(), "stories": n,
        "wins": wins, "ties": ties, "losses": losses,
        "log_loss": {"delta": total.headline_sum / total.rows as f64, "ci95": interval(headlines)},
        "story_log_loss": {"delta": total.story_sum / n as f64, "ci95": interval(equal)},
        "bootstrap": {"replicates": REPS, "splitmix64_state": STATE},
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::LN_2;

    fn close(value: &Value, expected: f64) {
        assert!(
            (value.as_f64().unwrap() - expected).abs() < 1e-12,
            "{value} vs {expected}"
        );
    }

    #[test]
    fn interleaved_stories_first_max_and_empty_class() {
        let p = [[0.5, 0.5, 0., 0.], [0.25; 4], [0., 0., 1., 0.]];
        let v = score(&[0, 1, 2], &[0, 1, 0], &p).unwrap();
        assert_eq!(v["support"], 3);
        assert_eq!(v["stories"], 2);
        assert_eq!(v["class_support"], json!([1, 1, 1, 0]));
        assert_eq!(
            v["confusion"],
            json!([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
        );
        close(&v["accuracy"], 2. / 3.);
        close(&v["macro_f1"], (2. / 3. + 1.) / 4.);
        close(&v["log_loss"], LN_2);
        close(&v["story_log_loss"], 1.25 * LN_2);
        close(
            &score(&[3], &[0], &p[..1]).unwrap()["log_loss"],
            -1e-15_f64.ln(),
        );
    }

    #[test]
    fn whole_story_resampling_and_seed_mean() {
        let a = vec![vec![[0.25; 4]; 5]; 3];
        let mut b = a.clone();
        for i in [0, 4] {
            b[0][i] = [1., 0., 0., 0.];
            b[1][i] = [0.5, 0.5, 0., 0.];
        }
        // On story 1 a one-bit gain cancels a one-bit loss across seeds.
        b[0][1] = [0.5, 0.5, 0., 0.];
        b[1][1] = [0.125, 0.875, 0., 0.];
        // Only the two-row story improves: (2 + 1 + 0)/3 bits per row.
        // Its multiplicity K ~ Binomial(4, 1/4) has 95% endpoints 0 and 3.
        let compare = |x: &[Vec<_>], y: &[Vec<_>]| paired(&[0; 5], &[0, 1, 2, 3, 0], x, y).unwrap();
        let v = compare(&a, &b);
        assert_eq!(v["wins"], 1);
        assert_eq!(v["ties"], 3);
        assert_eq!(v["losses"], 0);
        close(&v["log_loss"]["delta"], -2. * LN_2 / 5.);
        close(&v["story_log_loss"]["delta"], -LN_2 / 4.);
        close(&v["log_loss"]["ci95"][0], -6. * LN_2 / 7.);
        close(&v["story_log_loss"]["ci95"][0], -3. * LN_2 / 4.);
        for key in ["log_loss", "story_log_loss"] {
            close(&v[key]["ci95"][1], 0.);
        }
        assert_eq!(compare(&b, &a)["losses"], 1);
    }

    #[test]
    fn rejects_malformed_inputs() {
        let p = [[0.25; 4]];
        assert!(score::<4>(&[], &[], &[]).is_err());
        assert!(score(&[0], &[], &p).is_err());
        assert!(score::<4>(&[0], &[0], &[]).is_err());
        assert!(score(&[4], &[0], &p).is_err());
        assert!(score(&[0, 1], &[0, 2], &[p[0]; 2]).is_err());
        for bad in [f32::NAN, f32::INFINITY, -0.1, 0.3, 1.1] {
            assert!(score(&[0], &[0], &[[0.25, 0.25, 0.25, bad]]).is_err());
        }
        let a = vec![p.to_vec(); 3];
        assert!(paired(&[0], &[0], &a[..2], &a).is_err());
        let mut b = a.clone();
        b[2][0][3] = f32::NAN;
        assert!(paired(&[0], &[0], &a, &b).is_err());
        b[2].clear();
        assert!(paired(&[0], &[0], &b, &a).is_err());
    }
}
