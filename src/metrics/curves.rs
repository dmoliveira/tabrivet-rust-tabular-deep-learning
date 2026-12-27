//! Exact binary ROC area, average precision and threshold sweeps. Binning
//! probabilities would lose order near zero and one.
mod runs;
use anyhow::Result;
use runs::{Key, Runs};

/// Counts and areas above the current threshold.
#[derive(Default)]
pub(super) struct Curve {
    above: [u64; 2],
    twice_wins: u128,
    weighted_precision: f64,
}

impl Curve {
    fn advance(&mut self, [neg, pos]: [u64; 2]) {
        // A positive above a negative wins; a tied pair gets half credit.
        // proofs/Curve.lean bounds the sum for any u64 number of rows.
        self.twice_wins += u128::from(neg) * (2 * u128::from(self.above[1]) + u128::from(pos));
        self.above[0] += neg;
        self.above[1] += pos;
        if pos > 0 {
            let precision = self.above[1] as f64 / (self.above[0] + self.above[1]) as f64;
            self.weighted_precision += pos as f64 * precision;
        }
    }

    pub(super) fn finish(self) -> (Option<f64>, Option<f64>) {
        let [neg, pos] = self.above;
        let pairs = u128::from(neg) * u128::from(pos);
        (
            (pairs > 0).then(|| self.twice_wins as f64 / (2 * pairs) as f64),
            (pos > 0).then(|| self.weighted_precision / pos as f64),
        )
    }
}

// One 8 MiB sort buffer across all groups, regardless of key width.
const COMPACT_ROWS: usize = (8 << 20) / size_of::<u64>();
const WIDE_ROWS: usize = (8 << 20) / size_of::<u128>();
pub(crate) type Scores<const CHUNK: usize = COMPACT_ROWS> = Runs<u64, 8, CHUNK>;
pub(super) type ClassScores<const CHUNK: usize = WIDE_ROWS> = Runs<u128, 16, CHUNK>;

impl<const CHUNK: usize> ClassScores<CHUNK> {
    // One shared buffer. A column occupies its own range of keys. There
    // is no pooled curve: a row contributes to several different tasks.
    pub(super) fn push_class(&mut self, column: usize, order: u64, positive: bool) -> Result<()> {
        self.push_key(((column as u128) << 65) | (u128::from(order) << 1) | u128::from(positive))
    }

    pub(super) fn by_class(self, n: usize) -> Result<Vec<Curve>> {
        let mut curves = Vec::from_iter((0..n).map(|_| Curve::default()));
        self.ties(|key, counts| curves[(key >> 64) as usize].advance(counts))?;
        Ok(curves)
    }
}

pub(super) enum Ranking<const SMALL: usize = COMPACT_ROWS, const LARGE: usize = WIDE_ROWS> {
    Compact(Scores<SMALL>),
    Grouped64(Runs<u128, 16, LARGE>),
}

impl<const SMALL: usize, const LARGE: usize> Ranking<SMALL, LARGE> {
    pub(super) fn new(grouped_f64: bool) -> Self {
        if grouped_f64 {
            Self::Grouped64(Runs::default())
        } else {
            Self::Compact(Scores::default())
        }
    }

    pub(super) fn push(&mut self, score: f32, actual: usize, group: u16) -> Result<()> {
        let Self::Compact(rows) = self else {
            unreachable!("cannot mix ranking keys")
        };
        rows.push_group(score, actual, group)
    }

    pub(super) fn push_probability(&mut self, p: f64, actual: usize, group: u16) -> Result<()> {
        // Nonnegative finite IEEE values sort by unsigned bits. Drop the
        // sign of -0, leaving room for the label in an ungrouped u64.
        // The grouped layout widens *before* shifting. See GroupedCurve.lean.
        let bits = if p == 0. { 0 } else { p.to_bits() };
        match self {
            Self::Compact(rows) => {
                debug_assert_eq!(group, 0);
                rows.push_key((bits << 1) | actual as u64)
            }
            Self::Grouped64(rows) => {
                rows.push_key((u128::from(bits) << 17) | (u128::from(group) << 1) | actual as u128)
            }
        }
    }

    pub(super) fn curves(
        self,
        populations: usize,
        observe: impl FnMut(usize, [u64; 2], [u64; 2]),
    ) -> Result<Vec<Curve>> {
        match self {
            Self::Compact(rows) => rows.curves(populations, observe),
            Self::Grouped64(rows) => rows.curves(populations, observe),
        }
    }
}

impl<const CHUNK: usize> Scores<CHUNK> {
    pub fn push(&mut self, score: f32, actual: usize) -> Result<()> {
        self.push_group(score, actual, 0)
    }

    // Score first, population second, label last. A grouped row costs the
    // same eight bytes as an ungrouped row. Zero denotes the pooled report.
    pub(super) fn push_group(&mut self, score: f32, actual: usize, group: u16) -> Result<()> {
        // IEEE-754 negative bits run backwards. Canonicalize both zeros.
        let bits = if score == 0. { 0 } else { score.to_bits() };
        let key = if score < 0. { !bits } else { bits ^ (1 << 31) };
        self.push_key((u64::from(key) << 17) | (u64::from(group) << 1) | actual as u64)
    }

    #[cfg(test)]
    pub(super) fn finish(
        self,
        mut observe: impl FnMut([u64; 2], [u64; 2]),
    ) -> Result<(Option<f64>, Option<f64>)> {
        let mut curves = self.curves(1, |_, above, counts| observe(above, counts))?;
        Ok(curves.pop().unwrap().finish())
    }

    /// Descending distinct scores with [negative, positive] counts. Keep a
    /// tie group intact even when it crosses several sorted files.
    pub fn groups(self, mut visit: impl FnMut(f32, [u64; 2])) -> Result<()> {
        self.ties(|key, counts| {
            let key = (key >> 16) as u32;
            let sign = 1 << 31;
            visit(
                f32::from_bits(if key & sign == 0 { !key } else { key ^ sign }),
                counts,
            );
        })
    }
}

impl<K: Key<N>, const N: usize, const CHUNK: usize> Runs<K, N, CHUNK> {
    /// A tie in the pooled curve includes every population at that score.
    /// Advancing once per population would give their IDs a spurious order.
    pub(super) fn curves(
        self,
        populations: usize,
        mut observe: impl FnMut(usize, [u64; 2], [u64; 2]),
    ) -> Result<Vec<Curve>> {
        let mut curves = (0..populations)
            .map(|_| Curve::default())
            .collect::<Vec<_>>();
        let mut advance = |index: usize, counts| {
            let curve = &mut curves[index];
            observe(index, curve.above, counts);
            curve.advance(counts);
        };
        if populations == 1 {
            self.ties(|_, counts| advance(0, counts))?;
        } else {
            let mut score = None;
            let mut pooled = [0; 2];
            self.ties(|key, counts| {
                let next = key >> 16;
                if score.replace(next).is_some_and(|old| old != next) {
                    advance(0, pooled);
                    pooled = [0; 2];
                }
                advance(usize::from(key as u16), counts);
                pooled[0] += counts[0];
                pooled[1] += counts[1];
            })?;
            if score.is_some() {
                advance(0, pooled);
            }
        }
        Ok(curves)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_curve_credit_matches_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Curve.lean"])
            .output()?;
        anyhow::ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        anyhow::ensure!(text.lines().count() == 512, "incomplete ROC fixture");
        for line in text.lines() {
            let v = line
                .split_ascii_whitespace()
                .map(str::parse::<u128>)
                .collect::<Result<Vec<_>, _>>()?;
            let mut curve = Curve {
                above: [0, v[0].try_into()?],
                ..Default::default()
            };
            curve.advance([v[2].try_into()?, v[1].try_into()?]);
            assert_eq!(curve.twice_wins, v[3]);
        }
        Ok(())
    }

    #[test]
    fn spilled_and_in_memory_scores_match_exhaustive_tie_groups() -> Result<()> {
        let mut tiny = Scores::<3>::default();
        let mut normal = Scores::<1024>::default();
        let mut rows = Vec::new();
        for i in 0..107 {
            let z = [0., -0., -0.5, -1000., 1., 5., 1000., 1001.][i % 8];
            let y = usize::from(i % 5 < 2 || i % 8 == 7);
            rows.push((z, y));
            tiny.push(z, y)?;
            normal.push(z, y)?;
        }
        let (auc, ap) = tiny.finish(|_, _| {})?;
        assert_eq!((auc, ap), normal.finish(|_, _| {})?);
        let mut wins = 0.;
        let mut precision = 0.;
        let positives = rows.iter().filter(|r| r.1 == 1).count();
        for &(x, _) in rows.iter().filter(|r| r.1 == 1) {
            let (mut hits, mut count) = (0, 0);
            for &(score, label) in &rows {
                if label == 0 {
                    wins += if x == score {
                        0.5
                    } else {
                        f64::from(x > score)
                    };
                }
                if score >= x {
                    count += 1;
                    hits += label;
                }
            }
            precision += hits as f64 / count as f64;
        }
        assert_eq!(
            auc,
            Some(wins / (positives * (rows.len() - positives)) as f64)
        );
        assert!((ap.unwrap() - precision / positives as f64).abs() < 1e-14);
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_grouped_score_keys_match_packed_rows() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "GroupedCurve.lean"])
            .output()?;
        anyhow::ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        anyhow::ensure!(
            text.lines().count() == 192,
            "incomplete packed score fixture"
        );
        let mut rows = Scores::<128>::default();
        for line in text.lines().take(96) {
            let v = line
                .split_ascii_whitespace()
                .map(str::parse::<u64>)
                .collect::<Result<Vec<_>, _>>()?;
            let score = f32::from_bits(v[0].try_into()?);
            rows.push_group(score, v[2].try_into()?, v[1].try_into()?)?;
            assert_eq!(rows.buffer.last(), Some(&v[3]));
        }
        for line in text.lines().skip(96) {
            let v = line
                .split_ascii_whitespace()
                .map(str::parse::<u128>)
                .collect::<Result<Vec<_>, _>>()?;
            let p = f64::from_bits(v[0].try_into()?);
            let group = v[1].try_into()?;
            let mut scores: Ranking = Ranking::new(group != 0);
            scores.push_probability(p, v[2].try_into()?, group)?;
            let packed = match scores {
                Ranking::Compact(keys) => u128::from(keys.buffer[0]),
                Ranking::Grouped64(keys) => keys.buffer[0],
            };
            assert_eq!(packed, v[3]);
        }
        Ok(())
    }

    #[test]
    fn adjacent_probabilities_and_pooled_ties_survive_both_spill_layouts() -> Result<()> {
        use crate::metrics::ReviewReport;
        let half = 0.5_f64;
        let rows = [
            (1, half.next_up(), 1),
            (2, half, 0),
            (1, half, 1),
            (2, half, 1),
            (3, half, 0),
            (1, -0., 0),
            (2, 0., 1),
            (3, f64::from_bits(1), 0),
        ];
        for reverse in [false, true] {
            let mut compact = Ranking::<3, 3>::new(false);
            let mut wide = Ranking::<1, 1>::new(true);
            for i in 0..rows.len() {
                let (group, p, y) = rows[if reverse { rows.len() - 1 - i } else { i }];
                compact.push_probability(p, y, 0)?;
                wide.push_probability(p, y, group)?;
            }
            let mut pooled = ReviewReport::new(8, 4, 3);
            let mut grouped = pooled.clone();
            let budgets = [1, 50, 100];
            let mut single = compact.curves(1, |_, a, c| pooled.advance(&budgets, a, c))?;
            let curves = wide.curves(4, |id, a, c| {
                if id == 0 {
                    grouped.advance(&budgets, a, c);
                }
            })?;
            let areas: Vec<_> = curves.into_iter().map(Curve::finish).collect();
            assert_eq!(areas[0], single.pop().unwrap().finish());
            // Four wins above the tie, three per tied positive, half
            // a win for the last positive: 10.5 of 16 pairs.
            assert_eq!(
                areas[0],
                (Some(10.5 / 16.), Some((1. + 2. * 0.6 + 0.5) / 4.))
            );
            assert_eq!(areas[1], (Some(1.), Some(1.)));
            assert_eq!(areas[2], (Some(0.25), Some((0.5 + 2. / 3.) / 2.)));
            assert_eq!(areas[3], (None, None));
            assert_eq!(pooled, grouped);
            assert_eq!(pooled.budgets[0].reviewed, 0);
            let b = &pooled.budgets[1];
            assert_eq!((b.min_positives, b.max_positives), (2, 3));
            assert_eq!(b.expected_positives, 2.5);
            assert_eq!(b.tie.unwrap().rows, 4);
            assert_eq!(pooled.budgets[2].recall, Some(1.));
        }
        Ok(())
    }

    #[test]
    fn wide_tie_spans_a_read_block_and_the_tail() -> Result<()> {
        let mut scores = Ranking::<4099, 4099>::new(true);
        for i in 0..4095 {
            scores.push_probability(1., i % 2, 1)?;
        }
        for (p, y) in [
            (0.5, 1),
            (0.5, 0),
            (0.5, 1),
            (0., 0),
            (0.5, 0),
            (0.5_f64.next_up(), 1),
        ] {
            scores.push_probability(p, y, 1)?;
        }
        let mut counts = Vec::new();
        scores.curves(2, |id, _, tie| {
            if id == 0 {
                counts.push(tie);
            }
        })?;
        assert_eq!(counts, [[2048, 2047], [0, 1], [2, 2], [1, 0]]);
        Ok(())
    }

    #[test]
    fn pooled_and_local_ties_survive_spills_and_key_order() -> Result<()> {
        use crate::metrics::ReviewReport;
        let rows = [
            (1, 1., 1),
            (2, -0., 0),
            (3, 0., 1),
            (2, 0., 1),
            (1, -0., 0),
            (2, -0., 0),
            (1, 0., 1),
            (3, -1., 0),
        ];
        for reverse in [false, true] {
            let mut keys = Scores::<1>::default();
            for i in 0..rows.len() {
                let (group, score, label) = rows[if reverse { rows.len() - 1 - i } else { i }];
                keys.push_group(score, label, group)?;
            }
            let mut review = ReviewReport::new(8, 4, 1);
            let curves = keys.curves(4, |id, above, counts| {
                if id == 0 {
                    review.advance(&[50], above, counts);
                }
            })?;
            let areas = curves.into_iter().map(Curve::finish).collect::<Vec<_>>();
            // The first positive beats four negatives. Each of the other
            // three beats one and ties three. AP observes the entire tie.
            assert_eq!(
                areas[0],
                (Some(11.5 / 16.), Some((1. + 3. * (4. / 7.)) / 4.))
            );
            assert_eq!(areas[1], (Some(0.75), Some((1. + 2. / 3.) / 2.)));
            assert_eq!(areas[2], (Some(0.5), Some(1. / 3.)));
            assert_eq!(areas[3], (Some(1.), Some(1.)));
            let b = &review.budgets[0];
            assert_eq!((b.min_positives, b.max_positives), (1, 4));
            assert_eq!(b.expected_positives, 2.5);
            assert_eq!(b.tie.unwrap().rows, 6);
        }
        Ok(())
    }

    #[test]
    fn one_spill_keeps_a_tie_across_a_read_boundary_and_the_tail() -> Result<()> {
        let mut scores = Scores::<8195>::default();
        let mut groups = Vec::new();
        // 8191 higher scores, then three tied zeroes straddling 64 KiB.
        for i in 0..8191 {
            scores.push(1., i % 2)?;
        }
        for (z, y) in [(0., 0), (-0., 1), (0., 1), (-1., 0)] {
            scores.push(z, y)?;
        }
        let next = f32::from_bits(1);
        for (z, y) in [(0., 0), (next, 1), (-next, 0), (2., 1), (-2., 0)] {
            scores.push(z, y)?;
        }
        scores.groups(|z, counts| groups.push((z, counts)))?;
        assert_eq!(
            groups,
            [
                (2., [0, 1]),
                (1., [4096, 4095]),
                (next, [0, 1]),
                (0., [2, 2]),
                (-next, [1, 0]),
                (-1., [1, 0]),
                (-2., [1, 0]),
            ]
        );
        Ok(())
    }

    #[test]
    fn missing_classes_do_not_produce_fake_areas() -> Result<()> {
        for (label, ap) in [(0, None), (1, Some(1.))] {
            let mut scores = Scores::<4>::default();
            scores.push(0., label)?;
            assert_eq!(scores.finish(|_, _| {})?, (None, ap));
        }
        Ok(())
    }
}
