//! Compare categorical shares using the bounded training vocabulary.
use super::{CategoryCounts, CategorySummary, Observation, categories};
use serde::Serialize;
use std::collections::BTreeMap;

/// Total variation (TV) between two empirical distributions, in [0, 1].
/// Zero means identical proportions and one means disjoint support.
/// A large value measures a change in inputs, not a loss in accuracy.
///
/// ```
/// use tabrivet::{Config, data};
/// let c = Config::load("examples/shelf/recommend.yaml".as_ref())?;
/// let incoming = "examples/shelf/candidates.csv".as_ref();
/// let report = data::describe_csv(&c.schema, &c.data.train, incoming, &[])?;
/// let formats = &report.categorical[2];
/// assert_eq!(formats.comparison_unseen, 0);
/// // Audio rose from 19/40 to 6/9 even though every format was familiar.
/// assert!((formats.shift.total_variation - (6./9. - 19./40.)).abs() < 1e-12);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CategoryShift {
    /// Half the sum of absolute differences in shares, including missing values.
    pub total_variation: f64,
    /// The same calculation with rare training levels pooled as in the model.
    /// Missing, pooled rare and unseen (all-zero) inputs stay distinct.
    pub encoded_total_variation: f64,
    /// Largest absolute change before pooling; `None` if all shares match.
    /// Ties prefer known values in UTF-8 order, then missing, then unseen.
    pub largest: Option<CategoryChange>,
}

/// A training level or one of the two special buckets used in shift reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum CategoryBucket {
    Level(String),
    Missing,
    /// All previously unseen values combined. Their training share is zero.
    Unseen,
}

/// Counts and the signed difference in share for one bucket.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CategoryChange {
    #[serde(flatten)]
    pub bucket: CategoryBucket,
    pub train: u64,
    pub comparison: u64,
    /// Comparison share minus training share, using all rows in each file.
    pub share_change: f64,
}

pub(super) struct CategoryColumn {
    levels: Vec<CategoryCounts>,
    // Bucket → index into `levels` for occupied buckets. Empty for exact
    // inputs. Comparison rows never need a formatted bucket string.
    by_bucket: Vec<usize>,
    missing: u64,
    unseen: u64,
}

impl CategoryColumn {
    pub fn from_counts(counts: categories::Frequencies) -> Self {
        match counts {
            categories::Frequencies::Exact(map) => Self::new(map),
            categories::Frequencies::Hashed(histogram) => {
                let mut column = Self::new(BTreeMap::new());
                column.by_bucket = vec![usize::MAX; histogram.len()];
                for (bucket, train) in histogram.into_iter().enumerate() {
                    if train != 0 {
                        column.by_bucket[bucket] = column.levels.len();
                        column.levels.push(CategoryCounts {
                            value: format!("b{bucket:04}"),
                            train,
                            comparison: 0,
                        });
                    }
                }
                column
            }
        }
    }

    pub fn new(frequencies: BTreeMap<String, u64>) -> Self {
        Self {
            levels: frequencies
                .into_iter()
                .map(|(value, train)| CategoryCounts {
                    value,
                    train,
                    comparison: 0,
                })
                .collect(),
            by_bucket: Vec::new(),
            missing: 0,
            unseen: 0,
        }
    }

    pub fn compare(&mut self, value: &str) -> Observation {
        if categories::missing(value) {
            self.missing += 1;
            return Observation::Missing;
        }
        let index = if self.by_bucket.is_empty() {
            self.levels
                .binary_search_by(|l| l.value.as_str().cmp(value))
                .ok()
        } else {
            Some(self.by_bucket[categories::bucket(value, self.by_bucket.len())])
        };
        if let Some(level) = index.and_then(|i| self.levels.get_mut(i)) {
            level.comparison += 1;
            Observation::Known
        } else {
            self.unseen += 1;
            Observation::Unseen
        }
    }

    pub fn finish(mut self, name: &str, min_frequency: u32, n: u64, m: u64) -> CategorySummary {
        let train_missing = n - self.levels.iter().map(|l| l.train).sum::<u64>();
        let (mut train_rare, mut comparison_rare) = (0, 0);
        // TV equals the sum of increases. Cross-multiply before subtracting:
        // ties are exact even with unequal sample sizes, and the sum of all
        // increases is at most n*m, which fits u128 for any two u64 counts.
        // See proofs/Shift.lean for the half-L1 and pooling identities.
        let denominator = (u128::from(n) * u128::from(m)) as f64;
        let scaled = |train, comparison| {
            (
                u128::from(train) * u128::from(m),
                u128::from(comparison) * u128::from(n),
            )
        };
        let mut largest = None;
        let mut biggest = 0;
        let mut increase = |train, comparison, bucket: &dyn Fn() -> CategoryBucket| {
            let (a, b) = scaled(train, comparison);
            let delta = a.abs_diff(b);
            if delta > biggest {
                biggest = delta;
                let share = delta as f64 / denominator;
                largest = Some(CategoryChange {
                    bucket: bucket(),
                    train,
                    comparison,
                    share_change: if b > a { share } else { -share },
                });
            }
            b.saturating_sub(a)
        };
        let (mut common, mut rare) = (0, 0);
        for level in &self.levels {
            let gain = increase(level.train, level.comparison, &|| {
                CategoryBucket::Level(level.value.clone())
            });
            if level.train < u64::from(min_frequency) {
                train_rare += level.train;
                comparison_rare += level.comparison;
                rare += gain;
            } else {
                common += gain;
            }
        }
        common += increase(train_missing, self.missing, &|| CategoryBucket::Missing);
        // Grouping comparison-only values cannot cancel any changes.
        common += increase(0, self.unseen, &|| CategoryBucket::Unseen);
        let (a, b) = scaled(train_rare, comparison_rare);
        let shift = CategoryShift {
            total_variation: (common + rare) as f64 / denominator,
            encoded_total_variation: (common + b.saturating_sub(a)) as f64 / denominator,
            largest,
        };
        let train_levels = self.levels.len();
        let frequent_first = |x: &CategoryCounts, y: &CategoryCounts| {
            y.train.cmp(&x.train).then_with(|| x.value.cmp(&y.value))
        };
        if train_levels > 5 {
            self.levels.select_nth_unstable_by(5, frequent_first);
            self.levels.truncate(5);
            self.levels.shrink_to_fit();
        }
        self.levels.sort_unstable_by(frequent_first);
        CategorySummary {
            name: name.to_owned(),
            hash_buckets: (!self.by_bucket.is_empty()).then_some(self.by_bucket.len()),
            train_levels,
            min_frequency,
            train_missing,
            comparison_missing: self.missing,
            train_rare,
            comparison_rare,
            comparison_unseen: self.unseen,
            shift,
            top: self.levels,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn raw_level_swaps_can_disappear_after_pooling() {
        let mut column = CategoryColumn::new(BTreeMap::from([
            ("a".into(), 8),
            ("b".into(), 1),
            ("c".into(), 1),
        ]));
        for value in ["a", "a", "a", "a", "b"] {
            column.compare(value);
        }
        let shift = column.finish("topic", 2, 10, 5).shift;
        assert_eq!(shift.total_variation, 0.1);
        assert_eq!(shift.encoded_total_variation, 0.);
        // B gained as much as C lost. Resolve the tie by UTF-8 order.
        let change = shift.largest.unwrap();
        assert_eq!(change.bucket, CategoryBucket::Level("b".into()));
        assert_eq!(change.share_change, 0.1);
    }

    #[test]
    fn exact_shares_survive_large_counts_and_all_missing_training() {
        let n = u64::MAX;
        let mut column = CategoryColumn::new(BTreeMap::from([("x".into(), n - 1)]));
        column.levels[0].comparison = n - 2;
        column.missing = 2;
        let shift = column.finish("x", 1, n, n).shift;
        assert_eq!(shift.total_variation, 1. / n as f64);
        assert_eq!(shift.largest.unwrap().share_change, -1. / n as f64);

        let mut empty = CategoryColumn::new(BTreeMap::new());
        empty.compare("NULL");
        empty.compare("NA");
        assert_eq!(empty.finish("x", 1, 17, 2).shift.largest, None);
        let mut changed = CategoryColumn::new(BTreeMap::new());
        changed.compare("unseen");
        let shift = changed.finish("x", 2, 17, 1).shift;
        assert_eq!(shift.total_variation, 1.);
        assert_eq!(shift.encoded_total_variation, 1.);
        assert_eq!(shift.largest.unwrap().bucket, CategoryBucket::Missing);
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_positive_gains_match_half_l1() -> anyhow::Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Shift.lean"])
            .output()?;
        anyhow::ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let cases = std::str::from_utf8(&out.stdout)?;
        anyhow::ensure!(cases.lines().count() == 1600, "missing shift cases");
        for line in cases.lines() {
            let values = line
                .split_ascii_whitespace()
                .map(str::parse::<u64>)
                .collect::<Result<Vec<_>, _>>()?;
            let &[a, b, x, y, unseen, raw, encoded] = values.as_slice() else {
                anyhow::bail!("invalid shift case {line}");
            };
            let mut column = CategoryColumn::new(BTreeMap::from([
                ("a".into(), a),
                ("b".into(), b),
                ("common".into(), 5),
            ]));
            for (level, count) in [("a", x), ("b", y), ("common", 3), ("", 1), ("new", unseen)] {
                for _ in 0..count {
                    column.compare(level);
                }
            }
            let (n, m) = (a + b + 7, x + y + unseen + 4);
            let shift = column.finish("x", 5, n, m).shift;
            assert_eq!(shift.total_variation, raw as f64 / (n * m) as f64, "{line}");
            assert_eq!(
                shift.encoded_total_variation,
                encoded as f64 / (n * m) as f64,
                "{line}"
            );
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn distances_match_full_histograms_before_and_after_encoding(
            train in prop::collection::vec(0u8..14, 1..120),
            other in prop::collection::vec(0u8..24, 1..100),
            minimum in 1u32..15,
        ) {
            // Level 0 is missing. Keep even comparison-only names in the
            // reference histogram, unlike the bounded streaming calculation.
            let mut counts = [[0u64; 2]; 24];
            for &v in &train { counts[v as usize][0] += 1; }
            for &v in &other { counts[v as usize][1] += 1; }
            let levels = counts.iter().enumerate().skip(1).filter(|(_, c)| c[0] > 0)
                .map(|(i,c)| (i.to_string(),c[0])).collect();
            let mut column = CategoryColumn::new(levels);
            for &v in &other {
                if v == 0 { column.compare(""); } else { column.compare(&v.to_string()); }
            }
            let summary = column.finish("x", minimum, train.len() as u64, other.len() as u64);
            let distance = |histogram: &[[u64; 2]]| {
                histogram.iter().map(|&[a,b]| {
                    (a as f64/train.len() as f64 - b as f64/other.len() as f64).abs()
                }).sum::<f64>() / 2.
            };
            let mut encoded = [[0u64; 2]; 26];
            for (i, &[a, b]) in counts.iter().enumerate() {
                let slot = if i == 0 { 0 } else if a == 0 { 24 }
                    else if a < u64::from(minimum) { 25 } else { i };
                encoded[slot][0] += a;
                encoded[slot][1] += b;
            }
            let shift = summary.shift;
            prop_assert!((distance(&counts) - shift.total_variation).abs() < 1e-12);
            prop_assert!((distance(&encoded) - shift.encoded_total_variation).abs() < 1e-12);
            prop_assert!(shift.encoded_total_variation <= shift.total_variation);
            prop_assert_eq!(summary.comparison_unseen, encoded[24][1]);
            prop_assert_eq!([summary.train_rare,summary.comparison_rare],encoded[25]);
            let mut top = counts.iter().enumerate().skip(1).filter(|(_,c)| c[0] > 0)
                .map(|(i,c)| (std::cmp::Reverse(c[0]),i.to_string())).collect::<Vec<_>>();
            top.sort();
            prop_assert!(summary.top.iter().map(|l| &l.value).eq(top.iter().take(5).map(|p| &p.1)));
        }
    }
}
