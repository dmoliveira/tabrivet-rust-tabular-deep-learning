//! Exact binary ROC area, average precision and threshold sweeps. Binning
//! probabilities would lose order near zero and one.
use anyhow::Result;
use std::{
    collections::BinaryHeap,
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, Write},
};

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

// One 8-byte key per row. Keep at most one sorted file per power-of-two
// number of chunks, so even a billion-row job needs only about ten files.
#[derive(Default)]
pub(crate) struct Scores<const CHUNK: usize = 1_048_576> {
    buffer: Vec<u64>,
    levels: Vec<Option<File>>,
}

impl<const CHUNK: usize> Scores<CHUNK> {
    pub fn push(&mut self, score: f32, actual: usize) -> Result<()> {
        self.push_group(score, actual, 0)
    }

    // Score first, population second, label last. A grouped row costs the
    // same eight bytes as an ungrouped row. Zero denotes the pooled report.
    pub(super) fn push_group(&mut self, score: f32, actual: usize, group: u16) -> Result<()> {
        if self.buffer.len() == CHUNK {
            self.spill()?;
        }
        // IEEE-754 negative bits run backwards. Canonicalize both zeros.
        let bits = if score == 0. { 0 } else { score.to_bits() };
        let key = if score < 0. { !bits } else { bits ^ (1 << 31) };
        self.buffer
            .push((u64::from(key) << 17) | (u64::from(group) << 1) | actual as u64);
        Ok(())
    }

    fn spill(&mut self) -> Result<()> {
        let mut run = self.sorted_run()?;
        for slot in &mut self.levels {
            let Some(old) = slot.take() else {
                *slot = Some(run);
                return Ok(());
            };
            run = write_run(|out| merge([old, run], |key| Ok(out.write_all(&key.to_le_bytes())?)))?;
        }
        self.levels.push(Some(run));
        Ok(())
    }

    fn sorted_run(&mut self) -> Result<File> {
        self.buffer.sort_unstable();
        write_run(|out| {
            for key in self.buffer.drain(..).rev() {
                out.write_all(&key.to_le_bytes())?;
            }
            Ok(())
        })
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

    // The key passed to visit is the ordered score plus its 16-bit group.
    fn ties(mut self, mut visit: impl FnMut(u64, [u64; 2])) -> Result<()> {
        let mut previous = None;
        let mut counts = [0; 2];
        let mut push = |value: u64| {
            let key = value >> 1;
            if let Some(old) = previous.replace(key)
                && key != old
            {
                visit(old, counts);
                counts = [0; 2];
            }
            counts[(value & 1) as usize] += 1;
        };
        self.buffer.sort_unstable();
        if !self.levels.is_empty() {
            // The tail already fits the score buffer. Merge it in place,
            // avoiding one temporary file, its write and its read.
            merge(self.levels.into_iter().flatten(), |key| {
                while self.buffer.last().is_some_and(|&last| last >= key) {
                    push(self.buffer.pop().unwrap());
                }
                push(key);
                Ok(())
            })?;
        }
        for key in self.buffer.into_iter().rev() {
            push(key);
        }
        if let Some(key) = previous {
            visit(key, counts);
        }
        Ok(())
    }
}

fn write_run(write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<File> {
    let mut writer = BufWriter::with_capacity(128 << 10, tempfile::tempfile()?);
    write(&mut writer)?;
    let mut file = writer.into_inner().map_err(|e| e.into_error())?;
    file.rewind()?;
    Ok(file)
}

fn merge(
    files: impl IntoIterator<Item = File>,
    mut emit: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    const BLOCK: usize = 64 << 10;
    let mut readers = Vec::new();
    let mut heap = BinaryHeap::new();
    let next = |reader: &mut BufReader<File>| -> Result<u64> {
        let mut key = [0; 8];
        reader.read_exact(&mut key)?;
        Ok(u64::from_le_bytes(key))
    };
    let mut files = files.into_iter().peekable();
    while let Some(mut file) = files.next() {
        let bytes = file.metadata()?.len();
        anyhow::ensure!(
            bytes > 0 && bytes.is_multiple_of(8),
            "incomplete binary score run"
        );
        if readers.is_empty() && files.peek().is_none() {
            // A single sorted run needs no heap. Keep the same read budget
            // and feed the tail merge and tie counter across block boundaries.
            let mut block = vec![0; BLOCK];
            let mut left = bytes;
            while left != 0 {
                let n = left.min(BLOCK as u64) as usize;
                file.read_exact(&mut block[..n])?;
                for &key in block[..n].as_chunks::<8>().0 {
                    emit(u64::from_le_bytes(key))?;
                }
                left -= n as u64;
            }
            return Ok(());
        }
        let mut reader = BufReader::with_capacity(BLOCK, file);
        heap.push((next(&mut reader)?, readers.len()));
        readers.push((reader, bytes / 8 - 1));
    }
    while let Some(mut head) = heap.peek_mut() {
        let (key, i) = *head;
        emit(key)?;
        let (reader, remaining) = &mut readers[i];
        if *remaining != 0 {
            head.0 = next(reader)?;
            *remaining -= 1;
        } else {
            std::collections::binary_heap::PeekMut::pop(head);
        }
    }
    Ok(())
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
            text.lines().count() == 96,
            "incomplete packed score fixture"
        );
        let mut rows = Scores::<128>::default();
        for line in text.lines() {
            let v = line
                .split_ascii_whitespace()
                .map(str::parse::<u64>)
                .collect::<Result<Vec<_>, _>>()?;
            let score = f32::from_bits(v[0].try_into()?);
            rows.push_group(score, v[2].try_into()?, v[1].try_into()?)?;
            assert_eq!(rows.buffer.last(), Some(&v[3]));
        }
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
