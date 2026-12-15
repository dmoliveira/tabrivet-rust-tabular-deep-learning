//! Common file boundary for the Rust and optional XGBoost workers.
//! The two workers read exactly the same ordered binary features and labels.
use anyhow::{Result, ensure};
use std::{
    fs::{self, File},
    io::{BufReader, Read},
    path::Path,
};

pub const TOPICS: [&str; 4] = ["business", "entertainment", "health", "technology"];
pub const WIDTH: usize = 23_104;

// Row-major: u64 rows and columns, then each row's u64 length and
// (u32 index, f32 value) pairs. Little endian, independent of usize.
pub fn read_rows(
    dir: &Path,
    split: &str,
    mut append: impl FnMut(&[usize]) -> Result<()>,
) -> Result<Vec<u8>> {
    let rows = match split {
        "train" => 253_441,
        "validation" => 67_257,
        "test" => 80_508,
        _ => anyhow::bail!("unknown split"),
    };
    let mut input = BufReader::new(File::open(dir.join(format!("{split}.csr")))?);
    let mut word = [0; 8];
    input.read_exact(&mut word)?;
    ensure!(u64::from_le_bytes(word) == rows, "unexpected row count");
    input.read_exact(&mut word)?;
    ensure!(u64::from_le_bytes(word) == WIDTH as u64, "unexpected width");
    let mut indices = Vec::new();
    for _ in 0..rows {
        input.read_exact(&mut word)?;
        let n = usize::try_from(u64::from_le_bytes(word))?;
        ensure!(n <= WIDTH, "invalid row size");
        indices.clear();
        for _ in 0..n {
            input.read_exact(&mut word)?;
            let index = u32::from_le_bytes(word[..4].try_into()?) as usize;
            ensure!(
                index < WIDTH
                    && indices.last().is_none_or(|&i| i < index)
                    && word[4..] == 1_f32.to_le_bytes(),
                "invalid binary feature"
            );
            indices.push(index);
        }
        append(&indices)?;
    }
    ensure!(input.read(&mut word)? == 0, "trailing matrix data");
    let labels = fs::read(dir.join(format!("{split}.labels")))?;
    ensure!(labels.len() as u64 == rows && labels.iter().all(|&y| y < 4));
    Ok(labels)
}

pub struct Probabilities {
    out: csv::Writer<File>,
    rows: usize,
}

impl Probabilities {
    pub fn new(dir: &Path, split: &str) -> Result<Self> {
        ensure!(matches!(split, "validation" | "test"));
        let mut out = csv::Writer::from_writer(File::create_new(dir.join(format!("{split}.csv")))?);
        out.write_record(TOPICS)?;
        Ok(Self { out, rows: 0 })
    }

    pub fn push(&mut self, row: &[f32]) -> Result<()> {
        ensure!(row.len() == 4, "expected four probabilities");
        ensure!(row.iter().all(|p| (0.0..=1.0).contains(p)));
        ensure!((row.iter().copied().map(f64::from).sum::<f64>() - 1.).abs() < 1e-6);
        self.out.serialize(row)?;
        self.rows += 1;
        Ok(())
    }

    pub fn finish(mut self, expected: usize) -> Result<()> {
        ensure!(
            expected > 0 && expected == self.rows,
            "wrong prediction count"
        );
        self.out.flush()?;
        Ok(())
    }
}
