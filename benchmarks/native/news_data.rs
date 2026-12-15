//! Common file boundary for the Rust and optional XGBoost workers.
//! The two workers read exactly the same ordered binary features and labels.
use anyhow::{Result, ensure};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

pub const TOPICS: [&str; 4] = ["business", "entertainment", "health", "technology"];
pub const WIDTH: usize = 23_104;
pub const SENTIMENT: [&str; 2] = ["negative", "positive"];

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Task {
    News,
    Sentiment,
}

impl Task {
    pub fn labels(self) -> &'static [&'static str] {
        match self {
            Self::News => &TOPICS,
            Self::Sentiment => &SENTIMENT,
        }
    }

    pub fn dimensions(
        self,
        split: &str,
    ) -> Result<(
        std::ops::RangeInclusive<usize>,
        std::ops::RangeInclusive<usize>,
    )> {
        if self == Self::Sentiment {
            ensure!(
                matches!(
                    split,
                    "train" | "validation" | "source_test" | "target_test"
                ),
                "unknown sentiment split"
            );
            return Ok((1..=2000, 1..=100_000));
        }
        let rows = match split {
            "train" => 253_441,
            "validation" => 67_257,
            "test" => 80_508,
            _ => anyhow::bail!("unknown News split"),
        };
        Ok((rows..=rows, WIDTH..=WIDTH))
    }
}

// Row-major: u64 rows and columns, then each row's u64 length and
// (u32 index, f32 value) pairs. Little endian, independent of usize.
pub fn read_rows(
    task: Task,
    dir: &Path,
    split: &str,
    mut append: impl FnMut(&[usize]) -> Result<()>,
) -> Result<(Vec<u8>, usize)> {
    let (row_counts, widths) = task.dimensions(split)?;
    let mut input = BufReader::new(File::open(dir.join(format!("{split}.csr")))?);
    let mut word = [0; 8];
    input.read_exact(&mut word)?;
    let rows = usize::try_from(u64::from_le_bytes(word))?;
    ensure!(row_counts.contains(&rows), "unexpected row count");
    input.read_exact(&mut word)?;
    let width = usize::try_from(u64::from_le_bytes(word))?;
    ensure!(widths.contains(&width), "unexpected width");
    ensure!(
        input.get_ref().metadata()?.len() <= 32 << 20,
        "oversized sparse input"
    );
    let mut indices = Vec::new();
    for _ in 0..rows {
        input.read_exact(&mut word)?;
        let n = usize::try_from(u64::from_le_bytes(word))?;
        ensure!(n <= width, "invalid row size");
        indices.clear();
        for _ in 0..n {
            input.read_exact(&mut word)?;
            let index = u32::from_le_bytes(word[..4].try_into()?) as usize;
            ensure!(
                index < width
                    && indices.last().is_none_or(|&i| i < index)
                    && word[4..] == 1_f32.to_le_bytes(),
                "invalid binary feature"
            );
            indices.push(index);
        }
        append(&indices)?;
    }
    ensure!(input.read(&mut word)? == 0, "trailing matrix data");
    let mut input = File::open(dir.join(format!("{split}.labels")))?;
    let mut labels = vec![0; rows];
    input.read_exact(&mut labels)?;
    ensure!(
        input.read(&mut word)? == 0 && labels.iter().all(|&y| usize::from(y) < task.labels().len())
    );
    Ok((labels, width))
}

pub struct Probabilities {
    out: csv::Writer<File>,
    classes: usize,
    rows: usize,
}

impl Probabilities {
    pub fn new(task: Task, dir: &Path, split: &str) -> Result<Self> {
        task.dimensions(split)?;
        ensure!(task != Task::News || split != "train");
        let mut out = csv::Writer::from_writer(File::create_new(dir.join(format!("{split}.csv")))?);
        out.write_record(task.labels())?;
        Ok(Self {
            out,
            classes: task.labels().len(),
            rows: 0,
        })
    }

    pub fn push(&mut self, row: &[f32]) -> Result<()> {
        ensure!(row.len() == self.classes, "wrong probability count");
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
