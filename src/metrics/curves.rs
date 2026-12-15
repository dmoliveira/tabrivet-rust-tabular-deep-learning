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
struct Curve {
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

    fn finish(self) -> (Option<f64>, Option<f64>) {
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
    pub fn push(&mut self, logit: f32, actual: usize) -> Result<()> {
        if self.buffer.len() == CHUNK {
            self.spill()?;
        }
        // IEEE-754 negative bits run backwards. Canonicalize both zeros.
        let bits = if logit == 0. { 0 } else { logit.to_bits() };
        let key = if logit < 0. { !bits } else { bits ^ (1 << 31) };
        self.buffer.push((u64::from(key) << 1) | actual as u64);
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

    pub(super) fn finish(
        self,
        mut observe: impl FnMut([u64; 2], [u64; 2]),
    ) -> Result<(Option<f64>, Option<f64>)> {
        let mut curve = Curve::default();
        self.groups(|_, counts| {
            observe(curve.above, counts);
            curve.advance(counts);
        })?;
        Ok(curve.finish())
    }

    /// Descending distinct logits with [negative, positive] counts. Keep a
    /// tie group intact even when it crosses several sorted files.
    pub fn groups(mut self, mut visit: impl FnMut(f32, [u64; 2])) -> Result<()> {
        let decode = |key: u32| {
            let sign = 1 << 31;
            f32::from_bits(if key & sign == 0 { !key } else { key ^ sign })
        };
        let mut previous = None;
        let mut counts = [0; 2];
        let mut push = |value: u64| {
            let key = (value >> 1) as u32;
            if let Some(old) = previous.replace(key)
                && key != old
            {
                visit(decode(old), counts);
                counts = [0; 2];
            }
            counts[(value & 1) as usize] += 1;
        };
        if self.levels.is_empty() {
            self.buffer.sort_unstable();
            for key in self.buffer.into_iter().rev() {
                push(key);
            }
        } else {
            // Merge the last partial run directly, avoiding a cascade of
            // rewrites if the input is just short of a power of two chunks.
            let tail = self.sorted_run()?;
            merge(self.levels.into_iter().flatten().chain([tail]), |key| {
                push(key);
                Ok(())
            })?;
        }
        if let Some(key) = previous {
            visit(decode(key), counts);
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
    let mut readers = Vec::new();
    let mut heap = BinaryHeap::new();
    let next = |reader: &mut BufReader<File>| -> Result<u64> {
        let mut key = [0; 8];
        reader.read_exact(&mut key)?;
        Ok(u64::from_le_bytes(key))
    };
    for file in files {
        let bytes = file.metadata()?.len();
        anyhow::ensure!(
            bytes > 0 && bytes.is_multiple_of(8),
            "incomplete binary score run"
        );
        let mut reader = BufReader::with_capacity(64 << 10, file);
        heap.push((next(&mut reader)?, readers.len()));
        readers.push((reader, bytes / 8 - 1));
    }
    while let Some((key, i)) = heap.pop() {
        emit(key)?;
        let (reader, remaining) = &mut readers[i];
        if *remaining != 0 {
            heap.push((next(reader)?, i));
            *remaining -= 1;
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
    fn missing_classes_do_not_produce_fake_areas() -> Result<()> {
        for (label, ap) in [(0, None), (1, Some(1.))] {
            let mut scores = Scores::<4>::default();
            scores.push(0., label)?;
            assert_eq!(scores.finish(|_, _| {})?, (None, ap));
        }
        Ok(())
    }
}
