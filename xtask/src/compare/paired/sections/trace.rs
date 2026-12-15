//! A lossless projection for the two declared scores. Only local runs
//! retain the full CSVs. Recompute the projection from them when available.
use super::{K, design::Row};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub(super) const BYTES: usize = 11;

fn project(p: &[f64; K], label: usize) -> Result<(f64, [u8; 3])> {
    let total = p.iter().sum::<f64>();
    ensure!(
        (total - 1.).abs() <= 1e-6 && p.iter().all(|v| (0.0..=1.0).contains(v)),
        "invalid probability vector"
    );
    // Strict comparison preserves ascending class order at equal probability.
    let mut ids = [0, 1, 2];
    for i in 1..K {
        let mut at = i.min(3);
        while at > 0 && p[i] > p[ids[at - 1]] {
            if at < 3 {
                ids[at] = ids[at - 1];
            }
            at -= 1;
        }
        if at < 3 {
            ids[at] = i;
        }
    }
    Ok((p[label] / total, ids.map(|i| i as u8)))
}

pub(super) fn encode(path: &Path, rows: &[Row]) -> Result<Vec<u8>> {
    let mut csv = csv::Reader::from_path(path)?;
    let header =
        std::iter::once("prediction".to_owned()).chain((0..K).map(|i| format!("probability_{i}")));
    ensure!(
        csv.headers()?.iter().eq(header),
        "changed prediction columns"
    );
    let mut record = csv::StringRecord::new();
    let mut bytes = Vec::with_capacity(rows.len() * BYTES);
    for row in rows {
        ensure!(csv.read_record(&mut record)?, "short prediction file");
        let mut p = [0.; K];
        for (v, cell) in p.iter_mut().zip(record.iter().skip(1)) {
            *v = cell.parse()?;
        }
        let (prob, top) = project(&p, usize::from(row[9]))?;
        ensure!(record[0].parse::<u8>()? == top[0], "changed top prediction");
        bytes.extend(prob.to_le_bytes());
        bytes.extend(top);
    }
    ensure!(!csv.read_record(&mut record)?, "extra prediction");
    Ok(bytes)
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Group {
    pub rows: usize,
    pub log_loss: f64,
    pub hits: usize,
}

impl Group {
    fn observe(&mut self, p: f64, hit: bool) {
        self.rows += 1;
        self.log_loss -= p.max(f64::EPSILON).ln();
        self.hits += usize::from(hit);
    }

    fn finish(&mut self) -> Result<()> {
        ensure!(self.rows > 0, "missing current section");
        self.log_loss /= self.rows as f64;
        Ok(())
    }

    fn check(self, other: Self) -> Result<()> {
        ensure!(
            self.rows == other.rows
                && self.hits == other.hits
                && (self.log_loss - other.log_loss).abs() < 1e-12,
            "changed section or visitor score"
        );
        Ok(())
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Score {
    pub visitors: Group,
    pub groups: [Group; K],
    pub section_loss: f64,
}

impl Score {
    pub(super) fn read(bytes: &[u8], rows: &[Row]) -> Result<Self> {
        ensure!(bytes.len() == BYTES * rows.len());
        let mut score = Self::default();
        for (chunk, row) in bytes.as_chunks::<BYTES>().0.iter().zip(rows) {
            let p = f64::from_le_bytes(chunk[..8].try_into()?);
            let top = &chunk[8..];
            ensure!(
                (0.0..=1.0).contains(&p)
                    && top.iter().all(|&id| usize::from(id) < K)
                    && top[0] != top[1]
                    && top[0] != top[2]
                    && top[1] != top[2],
                "invalid compact prediction"
            );
            let rank = top.iter().position(|&id| id == row[9]);
            // A fourth-ranked class can receive at most a quarter of the mass.
            ensure!(p <= 1. / (rank.unwrap_or(3) + 1) as f64 + 1e-14);
            if rank == Some(0) {
                ensure!(p + 1e-14 >= 1. / K as f64);
            }
            score.visitors.observe(p, rank.is_some());
            score
                .groups
                .get_mut(usize::from(row[4]))
                .context("bad section")?
                .observe(p, rank.is_some());
        }
        score.visitors.finish()?;
        for group in &mut score.groups {
            group.finish()?;
        }
        score.section_loss = score.groups.iter().map(|g| g.log_loss).sum::<f64>() / K as f64;
        Ok(score)
    }

    pub(super) fn check(&self, other: &Self) -> Result<()> {
        self.visitors.check(other.visitors)?;
        for (a, b) in self.groups.iter().zip(&other.groups) {
            a.check(*b)?;
        }
        ensure!((self.section_loss - other.section_loss).abs() < 1e-12);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_section_and_sixteen_quiet_ones() -> Result<()> {
        let mut rows = vec![];
        let mut bytes = vec![];
        for group in (0..K).chain(std::iter::repeat_n(0, 15)) {
            let mut row = [0; 10];
            row[4] = group as u8;
            row[9] = 16;
            let mut p = [0.; K];
            p[16] = if group == 0 { 0.5 } else { 0.125 };
            p[0] = 0.25;
            p[1] = 0.125;
            p[4] = 0.125;
            if group > 0 {
                p[12] = 0.375;
            }
            let (truth, top) = project(&p, 16)?;
            assert_eq!(top, if group == 0 { [16, 0, 1] } else { [12, 0, 1] });
            bytes.extend(truth.to_le_bytes());
            bytes.extend(top);
            rows.push(row);
        }
        let s = Score::read(&bytes, &rows)?;
        assert_eq!((s.visitors.hits, s.visitors.rows), (16, 32));
        assert!((s.visitors.log_loss - 4f64.ln()).abs() < 1e-12);
        assert!((s.section_loss - 49. * 2f64.ln() / 17.).abs() < 1e-12);
        bytes[9] = 16;
        assert!(Score::read(&bytes, &rows).is_err());
        Ok(())
    }
}
