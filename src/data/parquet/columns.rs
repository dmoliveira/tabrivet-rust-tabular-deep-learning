use anyhow::{Context, Result, bail, ensure};
use csv::StringRecord;
use parquet::column::reader::ColumnReader;

pub(super) struct Group {
    columns: Vec<(bool, ColumnReader)>,
    started: bool,
}

impl Group {
    pub fn new(columns: Vec<(bool, ColumnReader)>) -> Self {
        Self {
            columns,
            started: false,
        }
    }

    pub fn fill(&mut self, batch: &mut Vec<StringRecord>, n: usize, offset: usize) -> Result<()> {
        use ColumnReader::*;
        batch.resize_with(n, StringRecord::new);
        for row in batch.iter_mut() {
            // Avoid keeping a previous outlier's allocation in every slot.
            if row.as_slice().len() > 32 * 1024 {
                *row = StringRecord::new();
            } else {
                row.clear();
            }
        }
        let mut remaining = 8 * 1024 * 1024_usize;
        for (nullable, column) in &mut self.columns {
            // Nulls consume definition levels but no physical values.
            macro_rules! read {
                ($reader:expr, $value:ident, $field:expr) => {{
                    let reader = $reader;
                    if !self.started && offset != 0 {
                        ensure!(
                            reader.skip_records(offset)? == offset,
                            "short Parquet checkpoint prefix"
                        );
                    }
                    let mut levels = Vec::new();
                    let mut values = Vec::new();
                    let (rows, present, count) = reader.read_records(
                        n,
                        nullable.then_some(&mut levels),
                        None,
                        &mut values,
                    )?;
                    ensure!(
                        rows == n
                            && count == n
                            && present == values.len()
                            && (!*nullable || levels.len() == n),
                        "short Parquet column"
                    );
                    let mut values = values.into_iter();
                    for (i, row) in batch.iter_mut().enumerate() {
                        if *nullable && levels[i] == 0 {
                            row.push_field("");
                        } else {
                            let $value = values.next().context("missing Parquet value")?;
                            let text: &str = $field;
                            remaining = remaining
                                .checked_sub(text.len())
                                .context("Parquet batch exceeds 8 MiB")?;
                            ensure!(
                                row.as_slice().len() + text.len()
                                    <= super::super::csv::RECORD_LIMIT,
                                "Parquet record exceeds 1 MiB"
                            );
                            row.push_field(text);
                        }
                    }
                    ensure!(values.next().is_none(), "extra Parquet values");
                }};
            }
            let mut integer = itoa::Buffer::new();
            let mut number = ryu::Buffer::new();
            match column {
                BoolColumnReader(r) => read!(r, x, if x { "1" } else { "0" }),
                Int32ColumnReader(r) => read!(r, x, integer.format(x)),
                Int64ColumnReader(r) => read!(r, x, integer.format(x)),
                FloatColumnReader(r) => read!(r, x, number.format(x)),
                DoubleColumnReader(r) => read!(r, x, number.format(x)),
                ByteArrayColumnReader(r) => read!(r, x, x.as_utf8()?),
                _ => bail!("unsupported Parquet column"),
            }
        }
        self.started = true;
        Ok(())
    }
}
